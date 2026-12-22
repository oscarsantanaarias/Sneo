import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { downloadState, modelCatalog, startDownload } from '../models.js';

test('the store offers the fast draft and puts it beside an installed model', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-store-'));
  const quant = path.join(folder, 'mine', 'UD-IQ3_S');
  fs.mkdirSync(quant, {recursive: true});
  const header = Buffer.alloc(24);
  header.write('GGUF');
  fs.writeFileSync(path.join(quant, 'Qwen4-35B-A3B-UD-IQ3_S.gguf'), header);
  const file = (name, size) => ({type: 'file', path: name, size, oid: name});
  const tree = [
    file('UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S.gguf', 24), file('UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K.gguf', 24),
    file('MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf', 7), file('MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf', 3), file('MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf', 5)
  ];
  const real = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const at = String(url);
    if(at.includes('/tree/')) return Response.json(at.includes('Qwen4-35B') ? tree : at.includes('Qwen3.6') ? [file('Qwen3.6-35B-A3B-Q4_K.gguf', 9)] : []);
    if(at.includes('/resolve/')) return new Response(at.includes('dflash') ? 'fffff' : at.includes('mtp') ? 'mmmmmmm' : header);
    if(at.endsWith('/api/models')) return Response.json({folder, architectures: ['qwen4exp', 'qwen35moe']});
    return Response.json({sha: 'one'});
  };
  t.after(() => {
    globalThis.fetch = real;
    fs.rmSync(folder, {recursive: true, force: true});
  });

  const before = (await modelCatalog('http://engine')).options;
  assert.equal(before.length, 3);
  const mine = before.find(item => item.quant === 'UD-IQ3_S');
  assert.equal(mine.installed, true);
  assert.equal(mine.draftNeeded, 12);
  assert.equal(before.find(item => item.family === 'Qwen3.6 35B-A3B').draftSize, 0);

  assert.equal((await startDownload(mine.id, 'http://engine', 'draft')).state, 'checking');
  while(['checking', 'downloading'].includes(downloadState().state)) await new Promise(done => setTimeout(done, 10));
  assert.equal(downloadState().problem, '');
  assert.equal(downloadState().state, 'done');
  assert.deepEqual(fs.readdirSync(path.join(folder, 'mine', 'MTP')).sort(), ['dflash-Qwen4-35B-A3B-Q8_0.gguf', 'mtp-Qwen4-35B-A3B-Q8_0.gguf']);
  assert.equal((await modelCatalog('http://engine')).options.find(item => item.quant === 'UD-IQ3_S').draftNeeded, 0);
});
