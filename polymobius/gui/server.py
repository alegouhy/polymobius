"""Web server of the graphical interface. Every request for data must carry the secret token of the link."""
import hmac
import json
import os
import secrets
import shutil
import socket
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .session import ROLES, Session

STATIC = Path(__file__).parent / 'static'
TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png'}
PAGES = {'/' if f.name == 'index.html' else '/' + f.name: f for f in STATIC.iterdir() if f.suffix in TYPES}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, body, kind='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, x, status=200):
        self._send(json.dumps(x).encode(), status=status)

    def _handle(self, post):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if not post and url.path in PAGES:
            f = PAGES[url.path]
            return self._send(f.read_bytes(), TYPES[f.suffix])
        if not hmac.compare_digest(self.headers.get('X-Token', '').encode(), self.server.token.encode()):
            self.close_connection = True
            return self._json(dict(error='open the link printed by polymobius gui'), 403)
        try:
            if q.get('role', 'reference') not in ROLES:
                raise ValueError('unknown surface')
            (self._post if post else self._get)(url.path, q)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except KeyError as e:
            self.close_connection = True
            self._json(dict(error=f'missing: {e}'), 400)
        except Exception as e:
            self.close_connection = True   # an unread request body may remain
            self._json(dict(error=str(e) or type(e).__name__), 400)

    def do_GET(self):
        self._handle(False)

    def do_POST(self):
        self._handle(True)

    def _get(self, path, q):
        s = self.server.session
        if path == '/api/state':
            self._json(s.state())
        elif path == '/api/array':
            self._send(memoryview(s.array(q['what'], q['role'], q.get('stage', 'before'), q.get('map'), q.get('show', 'own'), q.get('k', 3))).cast('B'),
                       'application/octet-stream')
        elif path == '/api/means':
            self._json(s.patches(q['role'], q.get('stage', 'before'), q.get('k', 3))[1])
        elif path == '/api/download':
            script, chosen = q['what'] == 'script', json.loads(q.get('formats', '{}'))
            what = q['what'].split(',') if ',' in q['what'] else q['what']
            self._send(s.script(chosen, q.get('k', 3)).encode() if script else s.archive(what, chosen, q.get('k', 3)), 'text/x-python; charset=utf-8' if script else 'application/zip')
        elif path == '/api/files':
            self._json(_list(q.get('path', '')))
        else:
            self._json(dict(error='not found'), 404)

    def _post(self, path, q):
        s, n = self.server.session, int(self.headers.get('Content-Length') or 0)
        if path == '/api/upload':
            d = Path(tempfile.mkdtemp(dir=self.server.folder))
            try:
                f = d / (Path(q['name'].replace('\\', '/')).name or 'file')
                with open(f, 'wb') as out:
                    while n > 0:
                        b = self.rfile.read(min(n, 1 << 20))
                        if not b:
                            raise ValueError('the upload was interrupted')
                        out.write(b)
                        n -= len(b)
                s.load(q['role'], q['kind'], str(f), uploaded=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)
            return self._json(s.state())
        if n > 1 << 20:
            raise ValueError('request too long')
        a = json.loads(self.rfile.read(n) or b'{}')
        if path == '/api/open':
            f = Path(a['path'].strip()).expanduser()
            if not f.is_file():
                raise ValueError(f'{f}: no such file')
            s.load(a['role'], a['kind'], str(f))
        elif path == '/api/compared':
            s.edit(a['id'], a.get('name'), bool(a.get('reverse')), bool(a.get('remove')), bool(a.get('current')))
        elif path == '/api/rename':
            s.rename(a['role'], a['old'], a['new'].strip())
        elif path == '/api/save':
            return self._json(s.save(a['folder'], a['what'], a.get('formats'), bool(a.get('replace')), a.get('k', 3)))
        elif path == '/api/example':
            s.load_example()
        elif path == '/api/mask':
            s.mask(**a)
        elif path == '/api/swap':
            s.swap()
        elif path == '/api/remesh':
            s.remesh(**a)
        elif path == '/api/unmesh':
            s.unmesh(**a)
        elif path == '/api/reset':
            s.reset(a['what'], a.get('role'))
        elif path == '/api/spherify':
            s.spherify(**a)
        elif path == '/api/register':
            s.register(**a)
        elif path == '/api/cancel':
            s.cancel()
        else:
            return self._json(dict(error='not found'), 404)
        self._json(s.state())


def _head(f):
    """First bytes of a FreeSurfer file, which tell surfaces (fffffe) from maps (ffffff)."""
    try:
        with open(f, 'rb') as h:
            return h.read(3).hex()
    except OSError:
        return ''


def _list(path):
    """Folders and files of a folder of this machine (the current one by default), or of the folder of a file."""
    d = Path(path.strip()).expanduser() if path.strip() else Path.cwd()
    if not d.exists():
        raise ValueError(f'{d}: no such file or folder')
    d = d.absolute()
    file = '' if d.is_dir() else d.name
    d, home, items = d.parent if file else d, Path.home(), []
    with os.scandir(d) as it:
        for e in it:
            if not e.name.startswith('.') or e.name == file:
                try:
                    folder, real = e.is_dir(), e.is_file()
                    if folder or real:
                        items.append(dict(name=e.name, folder=folder, size=0 if folder else e.stat().st_size, head=_head(e.path) if real and e.name[:3] in ('lh.', 'rh.') else ''))
                except OSError:
                    pass
    up = [d, *d.parents][::-1]
    if home in up:
        up = up[up.index(home):]
    places = [('Home', home), *([('Start folder', Path.cwd())] if Path.cwd() != home else []), ('Computer', Path(d.anchor))]
    return dict(path=str(d), file=file, parent=str(d.parent), crumbs=[('Home' if p == home else p.name or str(p), str(p)) for p in up], places=[(n, str(p)) for n, p in places],
                host=socket.gethostname() if 'SSH_CONNECTION' in os.environ else '', items=sorted(items, key=lambda x: (not x['folder'], x['name'].lower())))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def make_server(host='127.0.0.1', port=0, session=None):
    for p in [port] if port == 0 else range(port, port + 50):
        try:
            srv = Server((host, p), Handler)
            break
        except OSError:
            if p in (0, port + 49):
                raise
    srv.token, srv.session = secrets.token_urlsafe(24), session or Session()
    srv.temporary = tempfile.TemporaryDirectory(prefix='polymobius_')
    srv.folder = srv.temporary.name
    return srv


def serve(host='127.0.0.1', port=8050, browser=True, engine=None):
    srv = make_server(host, port, Session(engine=engine))
    name = 'localhost' if host in ('127.0.0.1', 'localhost') else socket.getfqdn() if host == '0.0.0.0' else host
    link = f'http://{name}:{srv.server_address[1]}/#token={srv.token}'
    if not browser or name != 'localhost' or 'SSH_CONNECTION' in os.environ:
        srv.session.host = socket.gethostname().split('.')[0]
    print(f'polymobius gui: {link}\nCtrl-C to stop.', flush=True)
    if browser:
        webbrowser.open(link)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        srv.server_close()
        srv.temporary.cleanup()
