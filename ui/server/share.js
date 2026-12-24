import express from 'express';
import http from 'http';
import crypto from 'crypto';
import fs from 'fs/promises';
import path from 'path';
import { spawn } from 'child_process';
import { paths } from './config.js';
import { pathExists, readSettings } from './storage.js';
import { answerOf, askedOf, readShareLog, writeShareLog } from './shareLog.js';

// una puerta para un amigo: solo deja hablar con el modelo, con su llave, y sale a internet por un tunel de cloudflare
const keyFile = () => path.join(paths.dataDir, 'share.json');
const allowed = new Set(['GET /v1/models', 'POST /v1/chat/completions', 'POST /v1/messages', 'POST /v1/messages/count_tokens']);
const tunnelName = process.platform === 'win32' ? 'cloudflared.exe' : 'cloudflared';
const tunnelAssets = {win32: 'cloudflared-windows-amd64.exe', linux: 'cloudflared-linux-amd64'};

let gate = null;
let tunnel = null;
let link = '';
let starting = false;
let problem = '';
let shared = 'first';

const newKey = () => `sneo-${crypto.randomBytes(24).toString('hex')}`;

const saveKey = async (key) => {
  await fs.mkdir(paths.dataDir, {recursive: true});
  await fs.writeFile(keyFile(), JSON.stringify({key}, null, 2), 'utf8');
  return key;
};

const readKey = async () => {
  try {
    const data = JSON.parse(await fs.readFile(keyFile(), 'utf8'));
    return data.key || await saveKey(newKey());
  } catch(e) {
    return await saveKey(newKey());
  }
};

const reject = (response, status, message) => {
  response.writeHead(status, {'Content-Type': 'application/json'});
  response.end(JSON.stringify({error: message}));
};

export const buildGate = ({readKey: currentKey, engineUrl, log = writeShareLog}) => http.createServer(async (request, response) => {
  const route = String(request.url || '').split('?')[0];
  const sent = Buffer.from(String(request.headers['x-api-key'] || String(request.headers.authorization || '').replace(/^Bearer /i, '')));
  const key = Buffer.from(await currentKey());

  const entry = {
    at: new Date().toISOString(),
    ip: String(request.headers['cf-connecting-ip'] || request.socket.remoteAddress || ''),
    country: String(request.headers['cf-ipcountry'] || ''),
    agent: String(request.headers['user-agent'] || '').slice(0, 200),
    route: `${request.method} ${route.slice(0, 200)}`
  };
  const refuse = (status, message) => {
    log({...entry, status, asked: '', answer: message});
    reject(response, status, message);
  };

  if(sent.length !== key.length || !crypto.timingSafeEqual(sent, key)) return refuse(401, 'wrong key');
  if(!allowed.has(`${request.method} ${route}`)) return refuse(404, 'not shared');
  if(!(Number(request.headers['content-length'] || 0) <= 32 * 1024 * 1024)) return refuse(413, 'request too large');
  if(request.method === 'POST' && !request.headers['content-length']) return refuse(411, 'length required');

  // la lista del motor trae todos los archivos del disco, al amigo solo se le dice el modelo que puede usar
  if(route === '/v1/models'){
    const name = await loadedName(await engineUrl());
    if(!name) return refuse(502, 'no model is running');
    response.writeHead(200, {'Content-Type': 'application/json'});
    return response.end(JSON.stringify({object: 'list', data: [{id: name, object: 'model', created: 0, owned_by: 'sneo'}]}));
  }

  const asked = [];
  const answered = [];
  let askedSize = 0;
  let answeredSize = 0;

  const headers = {'content-type': 'application/json'};
  if(request.headers['content-length']) headers['content-length'] = request.headers['content-length'];

  const upstream = http.request(new URL(route, await engineUrl()), {method: request.method, headers}, answer => {
    response.writeHead(answer.statusCode, {'Content-Type': answer.headers['content-type'] || 'application/json', 'Cache-Control': 'no-cache, no-transform'});
    answer.on('data', chunk => {
      if((answeredSize += chunk.length) < 4 * 1024 * 1024) answered.push(chunk);
    });
    answer.pipe(response);

    if(request.method === 'POST'){
      response.on('close', () => log({...entry, status: answer.statusCode, asked: askedOf(Buffer.concat(asked).toString()), answer: answerOf(Buffer.concat(answered).toString())}));
    }
  });

  upstream.on('error', () => response.headersSent ? response.end() : reject(response, 502, 'no model is running'));
  response.on('close', () => upstream.destroy());
  request.on('data', chunk => {
    if((askedSize += chunk.length) < 16 * 1024 * 1024) asked.push(chunk);
  });
  request.pipe(upstream);
});

// el motor escucha en ipv4, localhost en node puede irse a ::1
const secondUrl = 'http://127.0.0.1:8001';

const firstUrl = async () => {
  const settings = await readSettings();
  return (settings.providerBaseUrl || 'http://127.0.0.1:8000').trim().replace('//localhost', '//127.0.0.1');
};

export const engineUrl = async () => shared === 'second' ? secondUrl : await firstUrl();

const loadedName = async (url) => {
  try {
    const answer = await fetch(new URL('/api/pool', url), {signal: AbortSignal.timeout(2000)});
    const pool = await answer.json();
    return pool.generation === 'ready' ? String(pool.model?.name || '') : '';
  } catch(e) {
    return '';
  }
};

const tunnelFile = async () => {
  const file = path.join(paths.dataDir, tunnelName);

  if(await pathExists(file)){
    return file;
  }

  const asset = tunnelAssets[process.platform];

  if(!asset || process.arch !== 'x64'){
    throw new Error('Sharing needs a 64 bit Windows or Linux PC.');
  }

  const answer = await fetch(`https://github.com/cloudflare/cloudflared/releases/latest/download/${asset}`, {signal: AbortSignal.timeout(600000)});

  if(!answer.ok){
    throw new Error(`Could not download the tunnel program (${answer.status}).`);
  }

  await fs.mkdir(paths.dataDir, {recursive: true});
  await fs.writeFile(`${file}.part`, Buffer.from(await answer.arrayBuffer()), {mode: 0o755});
  await fs.rename(`${file}.part`, file);
  return file;
};

export const stopShare = () => {
  tunnel?.kill();
  gate?.closeAllConnections();
  gate?.close();
  tunnel = null;
  gate = null;
  link = '';
  starting = false;
};

const startShare = async () => {
  if(gate){
    return;
  }

  starting = true;
  problem = '';
  const server = buildGate({readKey, engineUrl});
  gate = server;

  try {
    await new Promise((done, fail) => server.once('error', fail).listen(0, '127.0.0.1', done));
    const file = await tunnelFile();

    if(gate !== server){
      return;
    }

    const child = spawn(file, ['tunnel', '--no-autoupdate', '--url', `http://127.0.0.1:${server.address().port}`], {windowsHide: true});
    tunnel = child;

    const watch = chunk => {
      const found = String(chunk).match(/https:\/\/(?!api\.)[a-z0-9-]+\.trycloudflare\.com/);

      if(found && tunnel === child){
        link = found[0];
        starting = false;
      }
    };

    const ended = () => {
      if(tunnel === child){
        stopShare();
        problem = 'The tunnel closed. Check the internet connection and turn sharing on again.';
      }
    };

    child.stdout.on('data', watch);
    child.stderr.on('data', watch);
    child.on('error', ended);
    child.on('exit', ended);
  } catch(e) {
    stopShare();
    problem = e.message;
  }
};

process.on('exit', () => tunnel?.kill());

const describe = async () => {
  const [first, second] = await Promise.all([firstUrl().then(loadedName), loadedName(secondUrl)]);

  return {
    enabled: Boolean(gate),
    starting,
    url: link ? `${link}/v1` : '',
    key: await readKey(),
    problem,
    shared,
    models: {first, second}
  };
};

export const shareAdmin = () => {
  const router = express.Router();

  router.get('/', async (req, res) => res.status(200).json(await describe()));

  router.post('/', async (req, res) => {
    if(req.body?.enabled === true){
      startShare();
    } else {
      problem = '';
      stopShare();
    }

    return res.status(200).json(await describe());
  });

  router.post('/model', async (req, res) => {
    if(!['first', 'second'].includes(req.body?.shared)){
      return res.status(400).json({message: 'Pick the first or the second model'});
    }

    shared = req.body.shared;
    return res.status(200).json(await describe());
  });

  router.get('/log', async (req, res) => res.status(200).json({entries: await readShareLog()}));

  router.post('/key', async (req, res) => {
    await saveKey(newKey());
    return res.status(200).json(await describe());
  });

  return router;
};
