"""Run an isolated CNN training job, record progress, export and verify ONNX."""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distribution import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    cfg = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
    status = {"state": "starting", "runner_pid": os.getpid(), "run_dir": str(run),
              "epoch": 0, "epochs": cfg["epochs"], "started_at": datetime.now().isoformat(timespec="seconds")}
    started = time.monotonic()

    def save():
        status["updated_at"] = datetime.now().isoformat(timespec="seconds")
        status["elapsed_seconds"] = round(time.monotonic() - started, 1)
        atomic_json(run / "status.json", status)

    checkpoint, info, onnx = (run / name for name in ("nightmare_map_cnn.pt", "nightmare_map_cnn_info.json", "nightmare_map_cnn.onnx"))
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    command = [sys.executable, "-u", str(ROOT / "tools/train_cnn_classifier.py"),
               "--profile", cfg["profile"], "--manifest", str(run / "manifest_snapshot.json"),
               "--checkpoint", str(checkpoint), "--info", str(info), "--arch", cfg["architecture"],
               "--width", str(cfg["image_size"][0]), "--height", str(cfg["image_size"][1]),
               "--epochs", str(cfg["epochs"]), "--batch-size", str(cfg["batch_size"]),
               "--num-workers", str(cfg["num_workers"]), "--lr", str(cfg["learning_rate"]),
               "--weight-decay", str(cfg["weight_decay"]), "--val-ratio", str(cfg["validation_ratio"]),
               "--seed", str(cfg["seed"]), "--device", cfg["device"],
               "--pretrained" if cfg["pretrained"] else "--no-pretrained"]
    atomic_json(run / "commands.json", {"training": command})
    save()
    try:
        with (run / "training.log").open("w", encoding="utf-8") as log, (run / "progress.log").open("w", encoding="utf-8") as progress, (run / "history.csv").open("w", newline="", encoding="utf-8") as history:
            writer = csv.DictWriter(history, fieldnames=["epoch", "train_loss", "val_loss", "val_accuracy", "val_top3_accuracy", "elapsed_seconds"])
            writer.writeheader()
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=progress,
                                       text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
            status.update(state="preparing_statistics", training_pid=process.pid)
            save()
            for line in process.stdout:
                log.write(line)
                log.flush()
                status["last_message"] = line.strip()
                if line.startswith("Device:"):
                    status["state"] = "training"
                match = re.match(r"epoch (\d+): train_loss=([\d.]+) val_loss=([\d.]+) val_acc=([\d.]+) val_top3=([\d.]+)", line)
                if match:
                    epoch, train_loss, val_loss, acc, top3 = match.groups()
                    metric = {"epoch": int(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss),
                              "val_accuracy": float(acc), "val_top3_accuracy": float(top3),
                              "elapsed_seconds": round(time.monotonic() - started, 1)}
                    writer.writerow(metric)
                    history.flush()
                    status.update(epoch=int(epoch), latest_metrics=metric)
                save()
            status["training_exit_code"] = process.wait()
        if status["training_exit_code"] != 0:
            raise RuntimeError(f"Training failed with exit code {status['training_exit_code']}; see progress.log")
        status["state"] = "exporting_onnx"
        save()
        export = [sys.executable, "-u", str(ROOT / "tools/export_cnn_onnx.py"), "--profile", cfg["profile"],
                  "--checkpoint", str(checkpoint), "--onnx", str(onnx), "--info", str(info), "--opset", "17"]
        atomic_json(run / "commands.json", {"training": command, "export": export})
        with (run / "export.log").open("w", encoding="utf-8") as log:
            subprocess.run(export, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Compare the deployed OpenCV path with the checkpoint on real held-out
        # images, one from every class. Do not replace the application's model.
        status["state"] = "verifying_onnx"
        save()
        import cv2
        import numpy as np
        import torch
        from src.cnn_classifier import OpenCVDNNClassifier, create_cnn_model, preprocess_for_cnn_array
        from src.utils import imread_unicode
        weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert weights["architecture"] == cfg["architecture"]
        assert weights["labels"] == cfg["labels"] and len(weights["labels"]) == cfg["num_classes"]
        model = create_cnn_model(cfg["num_classes"], cfg["architecture"], pretrained=False)
        model.load_state_dict(weights["model_state"])
        model.eval()
        classifier = OpenCVDNNClassifier(onnx, info)
        checks = []
        selected = {}
        with (run / "split.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["split"] == "validation" and row["label"] not in selected:
                    selected[row["label"]] = row["image"]
        for label in cfg["labels"]:
            image = imread_unicode(Path(selected[label]))
            blob = preprocess_for_cnn_array(image, tuple(weights["image_size"]), weights["mean"], weights["std"])[None]
            with torch.no_grad():
                torch_logits = model(torch.from_numpy(blob)).numpy()
            classifier.net.setInput(blob)
            cv_logits = classifier.net.forward()
            delta = float(np.max(np.abs(torch_logits - cv_logits)))
            same = int(torch_logits.argmax()) == int(cv_logits.argmax())
            assert same and np.allclose(torch_logits, cv_logits, rtol=0.001, atol=0.001), (label, delta)
            checks.append({"label": label, "predicted_label": cfg["labels"][int(cv_logits.argmax())], "max_absolute_logit_error": delta, "top1_consistent": same})
        atomic_json(run / "onnx_verification.json", {"success": True, "labels": cfg["num_classes"], "checks": checks})
        status.update(state="complete", checkpoint=str(checkpoint), onnx=str(onnx), info=str(info),
                      best_validation_accuracy=float(weights["val_accuracy"]), best_checkpoint_epoch=int(weights["epoch"]),
                      runtime_model_replaced=False, finished_at=datetime.now().isoformat(timespec="seconds"))
    except Exception:
        status.update(state="failed", error=traceback.format_exc(), finished_at=datetime.now().isoformat(timespec="seconds"))
    save()
    return 0 if status["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
