import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { downloadState, dropDownload, modelCatalog, startDownload, stopDownload } from '../models.js';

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

test('the store offers Hy4 with the draft layers of each version in its dfly2 folder', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-store-'));
  const file = (name, size) => ({type: 'file', path: name, size, oid: name});
  const header = Buffer.alloc(24);
  header.write('GGUF');
  const parts = (base) => ['IQ3_S', 'Q4_K_M', 'Q8_0', 'Q4_K_M_MTP_Q8_0'].flatMap(quant => [1, 2].map(n => file(`${base}-${quant}-0000${n}-of-00002.gguf`, 24)));
  const trees = {
    'Xylolabs/Hy4.1': [...parts('Hy4.1-flash'), file('mmproj-Hy4.1-flash-BF16.gguf', 3)],
    'AngelSlim/Hy4-flash': parts('Hy4-flash'),
    'tencent/Hy4.1': [file('model-00001-of-00132.safetensors', 9), file('model-00132-of-00132.safetensors', 5)],
    'tencent/Hy4-flash': [file('model-00148-of-00148.safetensors', 6)]
  };
  const real = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const at = String(url);
    if(at.includes('/tree/')) return Response.json(trees[Object.keys(trees).find(key => at.includes(key))] || []);
    if(at.includes('/resolve/')) return new Response(at.includes('tencent/Hy4.1') ? 'fffff' : header);
    if(at.endsWith('/api/models')) return Response.json({folder, architectures: ['hy_v4_flash']});
    return Response.json({sha: 'three'});
  };
  t.mock.timers.enable({apis: ['Date'], now: Date.now() + 1800000});
  t.after(() => {
    globalThis.fetch = real;
    fs.rmSync(folder, {recursive: true, force: true});
  });

  const list = (await modelCatalog('http://engine')).options;
  assert.deepEqual(list.map(item => [item.repo, item.quant, item.parts, item.draftSize]), [['Xylolabs/Hy4.1-flash-GGUF', 'Q4_K_M', 2, 5], ['Xylolabs/Hy4.1-flash-GGUF', 'IQ3_S', 2, 5], ['AngelSlim/Hy4-flash-GGUF', 'Q4_K_M', 2, 6]]);

  const own = path.join(folder, 'Hy4.1-flash-Q4_K_M');
  const wait = async () => {
    while(['checking', 'downloading'].includes(downloadState().state)) await new Promise(done => setTimeout(done, 10));
    assert.equal(downloadState().problem, '');
  };
  await startDownload(list[0].id, 'http://engine');
  await wait();
  assert.deepEqual(fs.readdirSync(own).sort(), ['Hy4.1-flash-Q4_K_M-00001-of-00002.gguf', 'Hy4.1-flash-Q4_K_M-00002-of-00002.gguf', 'dfly2']);
  assert.deepEqual(fs.readdirSync(path.join(own, 'dfly2')), ['model-00132-of-00132.safetensors']);

  // con el modelo ya puesto en otra carpeta el borrador baja al lado de ese
  fs.renameSync(own, path.join(folder, 'mine'));
  fs.rmSync(path.join(folder, 'mine', 'dfly2'), {recursive: true});
  assert.equal((await modelCatalog('http://engine')).options[0].draftNeeded, 5);
  await startDownload(list[0].id, 'http://engine', 'draft');
  await wait();
  assert.deepEqual(fs.readdirSync(path.join(folder, 'mine', 'dfly2')), ['model-00132-of-00132.safetensors']);
  assert.equal((await modelCatalog('http://engine')).options[0].draftNeeded, 0);
});

test('the store lists only the NemoChonk and Muse files the engine reads', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-store-'));
  const file = (name, size) => ({type: 'file', path: name, size, oid: name});
  const gb = 1024 ** 3;
  const trees = {
    'unsloth/NemoChonk': ['NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf', 'NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf', 'UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf'].map(name => file(name, 40 * gb)),
    'TensorFold/NemoChonk': [file('config.json', 1), file('model.safetensors', 7)],
    'unsloth/Muse': [file('Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf', 19 * gb), file('Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf', 13 * gb), file('Muse-Glimmer-1.5-30B-Q8_0.gguf', 29 * gb), file('Muse-Glimmer-1.5-30B-NVFP4.gguf', 16 * gb)],
    'meta-models/Muse': [file('Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', 15 * gb), file('dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', 5)]
  };
  const real = globalThis.fetch;
  let card = 24;
  globalThis.fetch = async (url) => {
    const at = String(url);
    if(at.includes('/tree/')) return Response.json(trees[Object.keys(trees).find(key => at.includes(key))] || []);
    if(at.endsWith('/api/models')) return Response.json({folder, architectures: ['nemochonk', 'muse-glimmer']});
    if(at.endsWith('/api/pool')) return Response.json({nodes: [{stats: {ramTotal: 96 * gb, gpu: {vramTotal: card * gb}}}]});
    return Response.json({sha: 'two'});
  };
  t.mock.timers.enable({apis: ['Date'], now: Date.now() + 3600000});
  t.after(() => {
    globalThis.fetch = real;
    fs.rmSync(folder, {recursive: true, force: true});
  });

  const list = (await modelCatalog('http://engine')).options;
  assert.deepEqual(list.map(item => item.quant).sort(), ['INT4-Q4_K', 'Q8_0', 'UD-IQ3_M', 'UD-IQ3_XXS', 'UD-Q5_K_M', 'UD-Q8_K_XL']);
  assert.equal(list.find(item => item.quant === 'UD-IQ3_XXS').recommended, true);
  assert.equal(list.find(item => item.quant === 'UD-IQ3_M').runs, 'Runs whole on the card, much slower than INT4');
  assert.equal(list.find(item => item.quant === 'INT4-Q4_K').draftSize, 5);
  assert.equal(list.find(item => item.quant === 'UD-Q5_K_M').draftSize, 5);
  assert.equal(list.find(item => item.quant === 'UD-Q5_K_M').runs, 'Runs whole on the card, finer weights but slower than INT4');
  assert.equal(list.find(item => item.quant === 'UD-IQ3_M').draftSize, 0);
  assert.equal(list.find(item => item.quant === 'INT4-Q4_K').recommended, true);
  assert.equal(list.find(item => item.quant === 'Q8_0').runs, 'Needs a card with more video memory');

  // el borrador de nemochonk se ofrece, se reconoce cuando esta y no se ofrece en una tarjeta chica
  const chonk = async () => (await modelCatalog('http://engine')).options.find(item => item.quant === 'UD-IQ3_XXS');
  assert.equal((await chonk()).draftNeeded, 7);
  fs.mkdirSync(path.join(folder, 'NemoChonk', 'DFlash2'), {recursive: true});
  fs.writeFileSync(path.join(folder, 'NemoChonk', 'DFlash2', 'model.safetensors'), '1234567');
  assert.equal((await chonk()).draftNeeded, 0);
  card = 8;
  assert.equal((await chonk()).draftSmall, true);
});

test('deleting a stopped download removes only what it brought', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-store-'));
  const header = Buffer.alloc(24);
  header.write('GGUF');
  const name = 'Muse-Glimmer-1.5-30B-UD-IQ3_M.gguf';
  const other = path.join(folder, 'Muse-Glimmer-1.5-30B', 'mine.gguf');
  fs.mkdirSync(path.dirname(other));
  fs.writeFileSync(other, 'mine');
  const real = globalThis.fetch;
  const now = Date.now;
  globalThis.fetch = async (url, options) => {
    const at = String(url);
    if(at.includes('/tree/')) return Response.json(at.includes('unsloth/Muse') ? [{type: 'file', path: name, size: 100, oid: name}] : []);
    if(at.includes('/resolve/')){
      if(options?.headers?.Range?.startsWith('bytes=0-')) return new Response(header);
      return new Response(new ReadableStream({start(out){
        out.enqueue(header);
        options?.signal?.addEventListener('abort', () => out.error(new Error('aborted')));
      }}));
    }
    if(at.endsWith('/api/models')) return Response.json({folder, architectures: ['muse-glimmer']});
    return Response.json({sha: 'two'});
  };
  Date.now = () => now() + 864e5;
  t.after(() => {
    globalThis.fetch = real;
    Date.now = now;
    fs.rmSync(folder, {recursive: true, force: true});
  });

  const id = (await modelCatalog('http://engine')).options[0].id;
  const part = path.join(folder, 'Muse-Glimmer-1.5-30B', `${name}.part`);
  const begin = async () => {
    await startDownload(id, 'http://engine');
    while(!fs.statSync(part, {throwIfNoEntry: false})?.size) await new Promise(done => setTimeout(done, 10));
  };

  await begin();
  stopDownload();
  while(downloadState().state !== 'paused') await new Promise(done => setTimeout(done, 10));
  assert.equal((await modelCatalog('http://engine')).options[0].partial, 24);
  assert.equal((await dropDownload(id, 'http://engine')).state, 'idle');
  assert.deepEqual(fs.readdirSync(path.dirname(part)), ['mine.gguf']);

  // tambien mientras baja
  await begin();
  assert.equal((await dropDownload(id, 'http://engine')).state, 'idle');
  assert.deepEqual(fs.readdirSync(path.dirname(part)), ['mine.gguf']);
});
