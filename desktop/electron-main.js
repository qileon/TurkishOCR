// TurkishOCR desktop app: starts the reading engine on this computer and shows it in a window.
const { app, BrowserWindow, shell } = require('electron');
const { spawn } = require('child_process');
const http = require('http');
const net = require('net');
const path = require('path');

let engine = null;

function freePort() {
  return new Promise((resolve) => {
    const s = net.createServer();
    s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)); });
  });
}

function enginePath() {
  // installed: resources/engine/engine.exe; while developing: desktop/engine/engine.exe
  const base = app.isPackaged ? process.resourcesPath : __dirname;
  return path.join(base, 'engine', 'engine.exe');
}

function waitFor(url, tries = 240) {
  return new Promise((resolve, reject) => {
    const check = (n) => http.get(url, (r) => { r.resume(); resolve(); })
      .on('error', () => (n > 0 ? setTimeout(() => check(n - 1), 500) : reject(new Error('engine did not start'))));
    check(tries);
  });
}

async function createWindow() {
  const win = new BrowserWindow({
    width: 1280, height: 900, minWidth: 820, minHeight: 600,
    title: 'TurkishOCR', backgroundColor: '#f5f5f7',
    icon: path.join(__dirname, 'assets', 'icon.png'),
    webPreferences: { nodeIntegration: false, contextIsolation: true },
  });
  win.setMenuBarVisibility(false);
  win.loadFile(path.join(__dirname, 'loading.html'));
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });

  const port = await freePort();
  engine = spawn(enginePath(), ['--port', String(port), '--no-browser'], { windowsHide: true });
  const url = `http://127.0.0.1:${port}/`;
  try {
    await waitFor(url);
    win.loadURL(url);
  } catch (e) {
    win.loadURL('data:text/html,<p style="font-family:sans-serif;padding:40px">TurkishOCR could not start. Please restart the app.</p>');
  }
}

app.whenReady().then(createWindow);
app.on('window-all-closed', () => app.quit());
app.on('will-quit', () => { if (engine) engine.kill(); });
