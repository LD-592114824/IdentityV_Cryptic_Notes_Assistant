"""Serve existing inspector and allowlisted images on loopback, read-only.

Same-origin assets let its existing canvas pixel/black-background transparency
code run in ordinary browsers without file-origin exceptions or browser flags.
"""
from pathlib import Path
import json, hashlib, mimetypes
from urllib.parse import quote
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler

ROOT=Path(__file__).resolve().parents[1]/'assets/debug/nightmare14_27_improved_point_pair_affines'
payload=json.loads((ROOT/'affine_candidates.json').read_text(encoding='utf8'))
files={};replacements={}
for record in payload['maps'].values():
    for field in ('template_image','route_image'):
        path=Path(record[field]).resolve()
        token=hashlib.sha256(str(path).encode()).hexdigest()[:24]
        files['/asset/'+token]=path
        replacements[path.as_uri()]='/asset/'+token
        replacements['file:///'+quote(path.as_posix())]='/asset/'+token

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        target=self.path.split('?',1)[0]
        if target in ('/','/index.html'):
            page=(ROOT/'inspector/index.html').read_text(encoding='utf8')
            for original,url in replacements.items():page=page.replace(original,url)
            body=page.encode('utf8');mime='text/html; charset=utf-8'
        elif target in files:
            path=files[target];body=path.read_bytes();mime=mimetypes.guess_type(path)[0] or 'application/octet-stream'
        else:
            self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',18742),Handler)
    (ROOT/'review_server.json').write_text(json.dumps({'url':'http://127.0.0.1:18742/','bind':'loopback','read_only':True}),encoding='utf8')
    server.serve_forever()
