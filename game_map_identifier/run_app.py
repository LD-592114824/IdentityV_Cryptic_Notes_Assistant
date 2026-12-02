import argparse
import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from src.distribution import prepare_user_workspace
    prepare_user_workspace()
    parser = argparse.ArgumentParser(description="第五人格摸金助手")
    parser.add_argument("--frontend", choices=("qt", "legacy_tk"), help="临时界面切换；默认使用 Qt")
    parser.add_argument("--release-smoke", metavar="REPORT", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.release_smoke:
        from src.release_smoke import run
        raise SystemExit(run(args.release_smoke))
    from src.app import main
    raise SystemExit(main(frontend=args.frontend))
