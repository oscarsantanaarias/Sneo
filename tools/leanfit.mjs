// como se estiman las partes de la salida que el borrador no lee (src/draftlean.h)
// node tools/leanfit.mjs <salida.h> <partes que dio leanpick> <filas...>
// cada archivo de filas trae, de 15 en 15, la entrada de la salida del borrador: 6656 numeros por fila
import fs from 'fs';

const [,, target, chosen, ...files] = process.argv;
const WIDTH = 6656, LINES = 6, NEAR = 9, LIMIT = 6000;
const read = chosen.split(',').map(Number), rest = Array.from({ length: WIDTH / 256 }, (_, u) => u).filter(u => !read.includes(u));
const at = rest.flatMap(u => Array.from({ length: 256 }, (_, i) => u * 256 + i));

const each = files.map(file => Math.floor(fs.statSync(file).size / (15 * WIDTH * 4)));
let skip = Math.max(1, Math.ceil(each.reduce((a, b) => a + b, 0) * NEAR / LIMIT));
// que no caiga siempre en la misma profundidad
if (skip % 3 == 0) skip++;
const rows = [], line = new Float32Array(WIDTH);
let turn = 0;
files.forEach((file, i) => {
    const from = fs.openSync(file, 'r');
    for (let group = 0; group < each[i]; group++) for (let depth = 0; depth < NEAR; depth++) {
        if (turn++ % skip) continue;
        fs.readSync(from, line, 0, WIDTH * 4, (group * 15 + depth) * WIDTH * 4);
        rows.push(Float32Array.from(at, c => line[c]));
    }
});
const mean = new Float64Array(at.length);
for (const row of rows) for (let i = 0; i < at.length; i++) mean[i] += row[i] / rows.length;
for (const row of rows) for (let i = 0; i < at.length; i++) row[i] -= mean[i];

// las direcciones en que mas cambian esas columnas, por iteracion de potencias
const dot = (a, b) => {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
};
const lines = Array.from({ length: LINES }, (_, d) => Float64Array.from(at, (_, i) => Math.sin((i + 1) * (d + 1.7))));
const clean = () => lines.forEach((a, d) => {
    for (let e = 0; e < d; e++) {
        const same = dot(a, lines[e]);
        for (let i = 0; i < a.length; i++) a[i] -= same * lines[e][i];
    }
    const size = Math.sqrt(dot(a, a));
    for (let i = 0; i < a.length; i++) a[i] /= size;
});
clean();
for (let round = 0; round < 30; round++) {
    const next = lines.map(a => new Float64Array(a.length));
    for (const row of rows) lines.forEach((a, d) => {
        const v = dot(a, row), to = next[d];
        for (let i = 0; i < to.length; i++) to[i] += v * row[i];
    });
    next.forEach((a, d) => lines[d].set(a));
    clean();
}
let left = 0, whole = 0;
for (const row of rows) {
    const all = dot(row, row);
    whole += all;
    left += all - lines.reduce((sum, a) => sum + dot(a, row) ** 2, 0);
}
console.log('filas', rows.length, 'sin explicar', (left / whole * 100).toFixed(1) + '%');

const most = lines.map(a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0));
const table = at.flatMap((_, i) => [Math.round(mean[i] * 1e4), ...lines.map((a, d) => Math.round(a[i] / most[d] * 1000))]);
let text = '#pragma once\n\n// que partes de 256 columnas de la salida lee el borrador (las primeras 12) y cuales se estiman\n// salen de tools/leanpick.cpp y tools/leanfit.mjs\n';
text += `#define DRAFT_PARTS "${[...read, ...rest].join(',')}"\n// siete numeros por columna estimada: su media por 10000 y cuanto pesa en 6 direcciones\ninline const short draftLeanTable[] = {\n`;
for (let i = 0; i < table.length; i += 28) text += '    ' + table.slice(i, i + 28).join(', ') + ',\n';
fs.writeFileSync(target, text + '};\n');
