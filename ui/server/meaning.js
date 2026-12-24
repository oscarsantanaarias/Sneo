import crypto from 'crypto';
import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { Transform } from 'stream';
import { pipeline } from 'stream/promises';
import { runnerUrl } from './config.js';
import { engineBase } from './engine.js';

const source = {
  url: 'https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.f16.gguf',
  size: 274290560,
  sha256: 'f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb'
};
let coming = null;
let done = 0;

// se baja una sola vez, la primera vez que hace falta, y solo queda si el contenido es el esperado
const download = async (file) => {
  const part = `${file}.${process.pid}.part`;
  const hash = crypto.createHash('sha256');
  done = 0;

  try {
    await fsp.mkdir(path.dirname(file), {recursive: true});
    const res = await fetch(source.url, {signal: AbortSignal.timeout(3600000)});
    if(!res.ok) throw new Error(`the search model download answered ${res.status}`);
    const count = new Transform({transform(chunk, encoding, next){
      hash.update(chunk);
      done += chunk.length;
      next(null, chunk);
    }});
    await pipeline(res.body, count, fs.createWriteStream(part));
    if(done !== source.size || hash.digest('hex') !== source.sha256) throw new Error('the search model did not arrive complete');
    await fsp.rename(part, file);
  } finally {
    await fsp.rm(part, {force: true});
  }
};

const askEngine = async (base, text) => {
  const res = await fetch(`${base}/api/meaning`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()})
  });
  return {status: res.status, data: await res.json().catch(() => ({}))};
};

const askOllama = async (text) => {
  const res = await fetch(`${runnerUrl}/api/embeddings`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({model: process.env.EMBED_MODEL || 'nomic-embed-text', prompt: text})
  });
  return (await res.json()).embedding;
};

// lo calcula el motor de Sneo; Ollama queda por si el motor esta cerrado o se eligio otro modelo
export const getEmbedding = async (value) => {
  const text = String(value || '').slice(0, 8000);
  let problem = 'the engine is closed';

  if(!process.env.EMBED_MODEL){
    const base = await engineBase();
    let reply = await askEngine(base, text).catch(() => null);

    if(reply?.status === 409 && /^https?:\/\/(localhost|127\.0\.0\.1)[:/]/.test(`${base}/`)){
      coming = coming || download(reply.data.file).finally(() => { coming = null; });
      coming.catch(() => {});
      const ready = await Promise.race([coming.then(() => true), new Promise(next => setTimeout(next, 20000, false))]);
      if(!ready) throw new Error(`Sneo is downloading its search model (${Math.round(done * 100 / source.size)}%), try again in a minute`);
      reply = await askEngine(base, text);
    }

    if(Array.isArray(reply?.data.embedding)) return reply.data.embedding;
    problem = reply?.data.error || problem;
  }

  const found = await askOllama(text).catch(() => null);
  if(!Array.isArray(found)) throw new Error(`Search by meaning is not available: ${problem}`);
  return found;
};
