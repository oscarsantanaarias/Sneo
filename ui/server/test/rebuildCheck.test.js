import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { runRebuild } from '../rebuild.js';
import { checkRebuilt } from '../rebuildCheck.js';

const original = {code: 'int __cdecl hit(int a1)\n{\n  return a1 + 2;\n}', calls: [{name: 'show'}], indirect: []};
const refused = (source, why, name = 'hit') => assert.throws(() => checkRebuilt(source, name, original), why);

test('refuses assembly, empty functions and unfinished code', () => {
  refused('int hit(int a){ __asm { mov eax, 1 } }', /assembly/);
  refused('__declspec(naked) int hit(int a){ a++; }', /assembly/);
  refused('void hit(int a){}', /is empty/);
  refused('int hit(int a){ /* nothing */ return 0; }', /is empty/);
  refused('int hit(int a){ return (-1); }', /is empty/);
  refused('int hit(int a){ return a; // TODO\n}', /TODO/);
  refused('int hit(int a);\nint other(){ return hit(2); }', /not in that file/);
});

test('accepts real code, also methods and constructors', () => {
  checkRebuilt('int hit(int a);\nint hit(int a)\n{\n  puts("TODO __asm }");\n  return a + 2;\n}', 'hit', original);
  checkRebuilt('int Unit::hit(int a) const { return hp - a; }', 'Unit::hit(int)', original);
  checkRebuilt('struct Unit { Unit(int h) : hp(h) {} };', 'Unit::Unit(int)', original);
  checkRebuilt('int hit(int a){ return other; }', 'hit', original);
  checkRebuilt('void hit(){}', 'hit', {code: 'void hit()\n{\n  ;\n}', calls: [], indirect: []});
  checkRebuilt('struct Unit { virtual ~Unit() {} };', 'Unit::~Unit(void)', {...original, calls: []});
});

test('walks a program through ida, virtual methods and callbacks included', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'sneo-rebuild-'));
  t.after(() => fs.rmSync(folder, {recursive: true, force: true}));
  const file = path.join(folder, 'rebuild.json');
  const at = {main: '401000', worker: '401100', hit: '401200'};
  const fn = (name, more) => ({ok: true, name, address: at[name], code: 'int f()\n{\n  return x();\n}', calls: [], indirect: [], taken: [], vtables: [], asm: [], ...more});
  const program = {
    401000: fn('main', {
      calls: [{name: 'printf', address: '402000', library: true}],
      taken: [{name: 'worker', address: '401100'}],
      vtables: [{address: '405000', class: 'Boss', slots: [{name: 'hit', address: '401200'}]}]
    }),
    401100: fn('worker', {indirect: [{at: '401110', slot: 0, text: 'call dword ptr [eax]'}]}),
    401200: fn('hit')
  };
  let source = '';
  const tools = {
    ask: async (command) => command === 'START' ? {bits: 32, file: 'a.exe', main: [{name: 'main', address: '401000'}]} : command === 'LIBS' ? {library: 1, functions: 4} : program[command.split(' ')[1]],
    readSource: async () => source,
    saveOriginal: async (name, address) => `original/${name}_${address}.c`
  };
  const run = (args) => runRebuild(file, args, tools);

  await run({action: 'start'});
  assert.equal((await run({action: 'next'})).original.code, program[401000].code);
  source = 'int main(){}';
  await assert.rejects(run({action: 'written', name: 'main', file: 'a.cpp'}), /is empty/);
  source = 'int main(){ return x(); } int worker(){ return x(); }';
  await run({action: 'written', name: 'main', file: 'a.cpp'});

  // renombrada en ida a medias: no puede salir dos veces
  program[401200].name = 'Boss::hit';
  const worker = await run({action: 'next'});
  assert.equal(worker.name, 'worker');
  assert.deepEqual(worker.original.indirect[0].candidates, [{class: 'Boss', name: 'hit'}]);
  await run({action: 'written', name: 'worker', file: 'a.cpp'});
  assert.deepEqual((await run({action: 'next'})).path, ['main', 'hit']);
  await assert.rejects(run({action: 'dance'}), /must be one of/);
});
