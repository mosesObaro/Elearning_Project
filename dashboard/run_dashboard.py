#!/usr/bin/env python3
"""
run_dashboard.py
Lightweight local HTTP server for the E-Learning Early Warning Dashboard.
Eliminates browser CORS restrictions on file:/// protocol.
"""
import os
import sys
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler

PORT = 8000

class CORSRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
        super().end_headers()

    def translate_path(self, path):
        # Gracefully remap legacy /backend/data/ requests to /data/
        if path.startswith('/backend/data/'):
            path = path.replace('/backend/data/', '/data/', 1)
        return super().translate_path(path)

    def do_GET(self):
        if self.path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

def main():
    dashboard_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(dashboard_dir)
    
    server_address = ('', PORT)
    httpd = HTTPServer(server_address, CORSRequestHandler)
    url = f'http://localhost:{PORT}/frontend/dashboard_interactive.html'
    
    print('=' * 70)
    print(f'E-Learning Early-Warning Dashboard running at: {url}')
    print('Serving frontend and data directories with CORS headers enabled.')
    print('Press Ctrl+C to stop the server.')
    print('=' * 70)
    
    try:
        webbrowser.open(url)
    except Exception:
        pass
        
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('Dashboard server stopped.')
        httpd.server_close()

if __name__ == '__main__':
    main()
