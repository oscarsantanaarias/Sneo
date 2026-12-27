import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { checkMapFiles, runRebuild } from '../rebuild.js';
import { checkRebuilt, checkSame, checkTexts, checkVirtual, readableNumbers } from '../rebuildCheck.js';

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

test('refuses decompiler output copied as source', () => {
  for(const line of ['int __thiscall hit(int a){ return a + b; }', 'int hit(int a){ return *(_DWORD *)(a + 4); }', 'int hit(int a){ goto LABEL_16; }', 'int hit(int a){ return sub_401CF5(a); }']) refused(line, /decompiler output/);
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
    readSources: async () => source,
    compile: async () => source.includes('broken') ? 'a.cpp(1): error C2065' : '',
    saveOriginal: async (name, address) => `original/${name}_${address}.c`
  };
  const run = (args) => runRebuild(file, args, tools);

  await run({action: 'start'});
  assert.equal((await run({action: 'next'})).original.code, program[401000].code);
  source = 'int main(){}';
  await assert.rejects(run({action: 'written', name: 'main', file: 'a.cpp'}), /is empty/);
  source = 'int main(){ return broken(); }';
  await assert.rejects(run({action: 'written', name: 'main', file: 'a.cpp'}), /does not compile[^]*C2065/);
  source = 'int main(){ return x(); } int worker(){ return x(); }';
  await run({action: 'written', name: 'main', file: 'a.cpp'});

  // renombrada en ida a medias: no puede salir dos veces
  program[401200].name = 'Boss::hit';
  const worker = await run({action: 'next'});
  assert.equal(worker.name, 'worker');
  assert.deepEqual(worker.original.indirect[0].candidates, [{class: 'Boss', name: 'hit'}]);
  await run({action: 'written', name: 'worker', file: 'a.cpp'});
  await run({action: 'moved', name: 'worker', file: 'src/core/a.cpp'});
  const hit = await run({action: 'next'});
  assert.deepEqual(hit.path, ['main', 'hit']);
  assert.deepEqual(hit.classes, [{class: 'Boss', methods: ['hit']}]);
  await assert.rejects(run({action: 'moved', name: 'hit', file: 'a.cpp', symbol: 'main'}), /only a written/);
  await assert.rejects(run({action: 'dance'}), /must be one of/);

  // rechazada tres veces por lo mismo: se aparta y se sigue
  await assert.rejects(run({action: 'blocked', name: 'hit', why: 'hard'}), /never sent/);
  source = 'int hit(){}';
  for(let i = 0; i < 2; i++) await assert.rejects(run({action: 'written', name: 'hit', file: 'b.cpp'}), /is empty/);
  const aside = await run({action: 'written', name: 'hit', file: 'b.cpp'});
  assert.equal(aside.accepted, false);
  assert.deepEqual([aside.setAside[0].name, aside.setAside[0].file], ['hit', 'b.cpp']);
  assert.match((await run({action: 'next'})).note, /set aside/);
});

test('the calls the compiler adds are not asked for and lowercase names count', () => {
  const lock = {code: '', calls: ['__imp_memset', '__imp_memmove', '_CxxThrowException', '__imp_timeGetTime'].map(name => ({name, import: true}))};
  checkSame('Info info = {}; timeGetTime();', 'lock', lock);
  assert.throws(() => checkSame('memset(a, 0, 4);', 'lock', lock), /timeGetTime/);
});

test('the model cannot write the map or the originals itself', () => {
  for(const args of [{file: 'rebuild.json'}, {file: '.\\original\\a.c'}, {target: 'original'}, {changes: [{file: 'a.cpp'}, {file: './rebuild.json'}]}]) assert.throws(() => checkMapFiles(args), /only by re_rebuild/);
  for(const args of [{file: 'src/main.cpp'}, {file: 'src/original_name.cpp'}, {}]) checkMapFiles(args);
});

test('the empty rows of a table count', () => {
  const rows = {strings: ['', '', '##']};
  checkTexts('x = {"", "", "##"};', 'load', rows);
  assert.throws(() => checkTexts('x = {"##", "##"};', 'load', rows), /2 empty strings/);
});

test('every string of the original has to be there exactly', () => {
  const strings = ['##  ##', '', 'a\n"b"', 'joined', 'vector too long'];
  checkTexts('x("##  ##"); y("a\\n\\"b\\""); z("joi"\n  "ned");', 'load', {strings});
  assert.throws(() => checkTexts('x("## ##"); // "##  ##"', 'load', {strings: ['##  ##']}), /missing or changed/);
});

test('numbers are readable and have to be in the source', () => {
  assert.equal(readableNumbers('a = -1053294592; b = 1082130432; f((LPVOID)0x3DE); c = 1073741823;'), 'a = -1053294592 /* -11.5 as float */; b = 1082130432 /* 4 as float */; f((LPVOID)0x3DE /* 990 */); c = 1073741823;');
  const jump = {calls: [], code: '{ vy = -1053294592; sub_402204((LPVOID)0x208); if(y > 448.0) x = 1.0; }'};
  checkSame('vy = -11.5f; sound(520); if(y > HEIGHT); const int HEIGHT = 448;', 'jump', jump);
  assert.throws(() => checkSame('vy = -4.0f; sound(520); 448', 'jump', jump), /11\.5/);
  assert.throws(() => checkSame('vy = -11.5f; sound(1007); 448', 'jump', jump), /520/);
});

test('windows calls and virtual methods cannot disappear', () => {
  const draw = {code: '', calls: [{name: 'Polygon', import: true}, {name: 'CreateWindowExA', import: true}, {name: 'sub_1'}]};
  checkSame('', 'make', {code: 'p = sub_1(0x614u);', calls: [{name: 'sub_1', type: 'int __cdecl(size_t Size)'}]});
  checkSame('Polygon(dc, p, 3); CreateWindow(a);', 'draw', draw);
  assert.throws(() => checkSame('CreateWindow(a); // Polygon', 'draw', draw), /Polygon/);
  assert.throws(() => checkRebuilt('void draw(int dc){ f(1); (void)dc; }', 'draw', original), /hides/);
  checkVirtual('struct A { virtual void draw(int dc) = 0; };', 'A::draw');
  checkVirtual('struct B : A { void draw(int dc) override; };', 'B::draw');
  assert.throws(() => checkVirtual('struct B { void draw(int dc); };', 'B::draw'), /virtual method/);
});
