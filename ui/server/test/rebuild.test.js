import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { rebuildBlocked, rebuildLeft, rebuildNext, rebuildProgress, rebuildRead, rebuildRefusal, rebuildStart, rebuildUnblock, rebuildVerified, rebuildWritten } from '../rebuild.js';

const start = async (t, roots = ['WinMain'], skip = []) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-rebuild-'));
  t.after(() => fs.rmSync(folder, {recursive: true, force: true}));
  const file = path.join(folder, 'rebuild.json');
  await rebuildStart(file, roots.map(name => ({name})), skip);
  return file;
};

const write = (file, name, ...calls) => rebuildWritten(file, name, {file: `${name}.c`, calls: calls.map(call => typeof call === 'string' ? {name: call} : call)});

// un programa con una funcion compartida, dos que se llaman entre si y librerias
const program = {
  WinMain: ['init', 'loop', 'shared'],
  init: ['shared', {name: 'CreateWindowExA', library: true}, '__security_check_cookie', 'zlib_inflate'],
  shared: ['guard_tower'],
  guard_tower: [],
  loop: ['tick'],
  tick: ['loop', 'shared']
};

const walk = async (file, most = 50) => {
  const order = [];
  for(let next = await rebuildNext(file); next && order.length < most; next = await rebuildNext(file)){
    order.push(next.name);
    await write(file, next.name, ...program[next.name]);
  }
  return order;
};

test('goes down in call order, once per function and without libraries', async (t) => {
  const file = await start(t, ['WinMain'], ['zlib_']);
  assert.deepEqual(await walk(file), ['WinMain', 'init', 'shared', 'guard_tower', 'loop', 'tick']);

  const map = await rebuildRead(file);
  for(const name of ['CreateWindowExA', '__security_check_cookie', 'zlib_inflate']) assert.equal(map.functions[name].state, 'library');
  assert.deepEqual({...rebuildProgress(map)}, {pending: 0, active: 0, written: 6, verified: 0, blocked: 0, library: 3, total: 6, next: null});
});

test('stays on the same function until it is written, also after closing', async (t) => {
  const file = await start(t);
  assert.equal((await rebuildNext(file)).name, 'WinMain');
  assert.equal((await rebuildNext(file)).name, 'WinMain');

  await write(file, 'WinMain', 'init', 'loop');
  await assert.rejects(write(file, 'loop'), /ask for the next/);
  assert.deepEqual((await rebuildNext(file)).path, ['WinMain', 'init']);
  await assert.rejects(write(file, 'loop'), /Finish init first/);
  await assert.rejects(rebuildWritten(file, 'init', {}), /no source file/);
  assert.equal((await rebuildRead(file)).active, 'init');
});

test('verifies from the bottom up, functions that call each other included', async (t) => {
  const file = await start(t, ['WinMain'], ['zlib_']);
  await walk(file);
  await assert.rejects(rebuildVerified(file, 'WinMain'), /Verify first/);
  await assert.rejects(rebuildVerified(file, 'tick'), /shared/);
  for(const name of ['guard_tower', 'shared', 'tick', 'loop', 'init', 'WinMain']) await rebuildVerified(file, name);
  assert.equal(rebuildProgress(await rebuildRead(file)).verified, 6);
  await assert.rejects(rebuildVerified(file, 'WinMain'), /is verified/);
});

test('a blocked function is set aside and the walk goes on, also below it', async (t) => {
  const file = await start(t);
  await rebuildNext(file);
  await write(file, 'WinMain', 'odd', 'loop');
  await rebuildNext(file);
  await rebuildBlocked(file, 'odd', 'jump table not resolved', {calls: [{name: 'below'}]});
  assert.equal((await rebuildRead(file)).active, '');
  for(const name of ['below', 'loop']){
    assert.equal((await rebuildNext(file)).name, name);
    await write(file, name);
  }
  assert.equal((await rebuildNext(file)).state, 'blocked');
  assert.equal(await rebuildLeft(path.dirname(file)), null);
  assert.equal(rebuildProgress(await rebuildRead(file)).setAside[0].name, 'odd');

  await rebuildUnblock(file, 'odd', {library: true});
  assert.equal(await rebuildNext(file), null);
});

test('one function at a time: no files out of turn and no mass decompiling', async (t) => {
  const file = await start(t);
  const folder = path.dirname(file);
  const no = (tool, args, message) => rebuildRefusal(folder, tool, args, message);
  fs.writeFileSync(path.join(folder, 'old.cpp'), '');
  assert.match(await no('write_file', {file: 'a.cpp'}), /Call re_rebuild next/);
  assert.match(await no('ida', {command: 'DECOMPILE 401B40'}), /next function is WinMain/);
  assert.equal(await no('ida', {command: 'DECOMPILE 401B40'}, 'what does sub_401B40 do?'), '');
  assert.equal(await no('ida', {command: 'XREFS 401B40'}), '');

  await rebuildNext(file, ['old.cpp']);
  assert.equal(await no('write_file', {file: 'a.h'}), '');
  assert.equal(await no('write_file', {file: 'a.cpp'}), '');
  fs.writeFileSync(path.join(folder, 'a.cpp'), '');
  assert.equal(await no('write_file', {file: 'a.cpp'}), '');
  assert.equal(await no('write_file', {file: 'old.cpp'}), '');
  assert.match(await no('write_file', {file: 'b.cpp'}), /a\.cpp is not accepted yet/);
  assert.match(await no('re_map', {address: '401B40'}), /One function/);
  for(const address of ['1', '2', '1']) assert.equal(await no('ida', {command: `DECOMPILE 40100${address}`}), '');
  assert.match(await no('ida', {command: 'DISASM sub_401005 50'}), /already read 2/);
  assert.match(await no('ida', {command: 'DECOMP_XREF 401006'}), /already read 2/);
  assert.deepEqual(await rebuildLeft(folder), {name: 'WinMain', active: true, done: 0, total: 1});
  assert.equal(await no('delete_path', {}), '');
  assert.equal(await rebuildRefusal(os.tmpdir(), 'write_file', {file: 'x.cpp'}), '');
});

test('a callback added later is another root', async (t) => {
  const file = await start(t);
  await rebuildNext(file);
  await write(file, 'WinMain');
  assert.equal(await rebuildNext(file), null);
  await rebuildStart(file, [{name: 'WndProc'}]);
  assert.deepEqual((await rebuildNext(file)).path, ['WndProc']);
});
