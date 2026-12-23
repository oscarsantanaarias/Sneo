// ajusta la red que arma el arbol de borradores (src/draftodds.h) con notas de textos escritos por Sneo
// node tools/draftfit.mjs <salida.h> <notas...>
// cada nota son 41 numeros: 8 del nodo, los 16 puntajes del borrador y lo que quiso el modelo para 17 candidatos (facts en src/drafttree.h)
import fs from 'fs';

const [,, target, ...files] = process.argv;
const SIZE = 41, INPUTS = 15, HIDDEN = 32, HEADS = 4, REACH = 24;
let seed = 7;
const random = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;

// las mismas entradas que DraftPlanner::weigh: los 16 candidatos, el repetido si no esta entre ellos, y todo lo demas
const learn = [], check = [];
files.forEach((file, order) => {
    const raw = fs.readFileSync(file), data = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length - raw.length % (SIZE * 4)));
    for (let at = 0; at < data.length; at += SIZE) {
        const [depth, known, length, count, share, spread, doubt, said] = data.subarray(at, at + 8);
        const logs = data.subarray(at + 8, at + 24), wanted = data.subarray(at + 24, at + 41), top = Math.max(...logs);
        const node = [depth / 15, depth ? 0 : 1, known, length / REACH, share, Math.log1p(count) / 4, spread / 2, doubt / 2];
        const rows = [], base = [], goal = [];
        for (let k = 0; k < 16; k++) {
            const log = Math.max(logs[k], -12);
            rows.push(...node, log / 4, (log - top) / 4, Math.exp(log), k == said ? 1 : 0, k / 16, 0, 0);
            base.push(log);
            goal.push(wanted[k]);
        }
        if (said == 16) {
            rows.push(...node, -1.5, (-6 - top) / 4, 0, 1, 0, 1, 0);
            base.push(-6);
            goal.push(wanted[16]);
        }
        rows.push(...node, 0, 0, 0, 0, 0, 0, 1);
        base.push(-2);
        goal.push(Math.max(0, 1 - goal.reduce((a, b) => a + b, 0)));
        (order % 4 == 3 ? check : learn).push({ x: Float32Array.from(rows), base, goal, count: goal.length });
    }
});
console.log('nodos', learn.length, 'para comprobar', check.length);

// una capa oculta con rampa: pesos por entrada, sesgos y despues las cuatro salidas
const HEAD = HIDDEN * (INPUTS + 1), COUNT = HEAD + HEADS * (HIDDEN + 1);
const w = Float64Array.from({ length: COUNT }, (_, i) => (random() - 0.5) * (i < HIDDEN * INPUTS ? 0.5 : 0.1));
const g = new Float64Array(COUNT), m = new Float64Array(COUNT), v = new Float64Array(COUNT);
const act = new Float64Array(18 * HIDDEN), out = new Float64Array(18 * HEADS), error = new Float64Array(18 * HEADS);
const softmax = list => {
    const top = Math.max(...list), all = list.map(x => Math.exp(x - top)), sum = all.reduce((a, b) => a + b, 0);
    return all.map(x => x / sum);
};
const look = node => {
    for (let k = 0; k < node.count; k++) {
        for (let j = 0, p = 0; j < HIDDEN; j++) {
            let sum = w[HIDDEN * INPUTS + j];
            for (let i = 0; i < INPUTS; i++) sum += w[p++] * node.x[k * INPUTS + i];
            act[k * HIDDEN + j] = sum > 0 ? sum : 0.1 * sum;
        }
        for (let h = 0, p = HEAD; h < HEADS; h++, p += HIDDEN + 1) {
            let sum = w[p + HIDDEN];
            for (let j = 0; j < HIDDEN; j++) sum += w[p + j] * act[k * HIDDEN + j];
            out[k * HEADS + h] = sum;
        }
    }
    const inside = node.count - 1, pick = h => node.base.map((b, k) => b + out[k * HEADS + h]);
    const wide = softmax(pick(1).slice(0, inside)), least = Math.max(...wide) / 50, sum = wide.reduce((a, q) => a + (q < least ? 0 : q), 0);
    return { hope: softmax(pick(0)), wide, draw: wide.map(q => q < least ? 0 : q / sum), kept: node.base.map((_, k) => 1 / (1 + Math.exp(-out[k * HEADS + 2]))), after: softmax(pick(3)) };
};
// lo que le queda al modelo cuando falla el sorteado
const leftover = (node, draw) => {
    const left = node.goal.map((x, k) => Math.max(0, x - (draw[k] || 0)));
    return [left, left.reduce((a, b) => a + b, 0)];
};
const back = node => {
    for (let k = 0; k < node.count; k++) for (let j = 0; j < HIDDEN; j++) {
        const value = act[k * HIDDEN + j];
        let slope = 0;
        for (let h = 0; h < HEADS; h++) {
            const e = error[k * HEADS + h], p = HEAD + h * (HIDDEN + 1);
            g[p + j] += e * value;
            if (j == 0) g[p + HIDDEN] += e;
            slope += e * w[p + j];
        }
        if (value < 0) slope *= 0.1;
        g[HIDDEN * INPUTS + j] += slope;
        for (let i = 0; i < INPUTS; i++) g[j * INPUTS + i] += slope * node.x[k * INPUTS + i];
    }
};
const report = list => {
    let hope = 0, match = 0, said = 0, after = 0, lost = 0;
    for (const node of list) {
        const now = look(node), [left, sum] = leftover(node, now.draw);
        node.goal.forEach((x, k) => {
            if (x > 0) hope -= x * Math.log(now.hope[k] + 1e-9);
            if (left[k] > 0) after -= left[k] * Math.log(now.after[k] + 1e-9);
        });
        now.draw.forEach((q, k) => {
            match += Math.min(q, node.goal[k]);
            said += q * now.kept[k];
        });
        lost += sum;
    }
    const n = list.length;
    return `error ${(hope / n).toFixed(4)} | sorteo aceptado ${(match / n).toFixed(4)}, la red dice ${(said / n).toFixed(4)} | suplentes ${(after / lost).toFixed(4)}`;
};

const ROUNDS = 30, BATCH = 64;
for (let round = 0, step = 0; round < ROUNDS; round++) {
    const rate = 0.004 * (0.5 + 0.5 * Math.cos(Math.PI * round / ROUNDS)) + 0.0001, order = learn.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
    }
    order.forEach((i, turn) => {
        const node = learn[i], now = look(node), inside = node.count - 1, [left, sum] = leftover(node, now.draw);
        // al principio el sorteo imita al modelo, despues lo que cuenta es cuanto coincide con el
        const copy = round < 4 ? 1 : 0.1;
        let known = 0, gain = 0;
        for (let k = 0; k < inside; k++) {
            known += node.goal[k];
            if (now.wide[k] < node.goal[k]) gain += now.wide[k];
        }
        for (let k = 0; k < node.count; k++) {
            const e = k * HEADS, q = now.wide[k], draw = now.draw[k] || 0;
            error[e] = now.hope[k] - node.goal[k];
            error[e + 1] = k == inside ? 0 : copy * (q * known - node.goal[k]) - 2 * q * ((q < node.goal[k] ? 1 : 0) - gain);
            error[e + 2] = draw > 0 ? draw * (now.kept[k] - Math.min(1, node.goal[k] / draw)) : 0;
            error[e + 3] = now.after[k] * sum - left[k];
        }
        back(node);
        if (turn % BATCH < BATCH - 1) return;
        step++;
        for (let i = 0; i < COUNT; i++) {
            const slope = g[i] / BATCH;
            m[i] = 0.9 * m[i] + 0.1 * slope;
            v[i] = 0.999 * v[i] + 0.001 * slope * slope;
            w[i] -= rate * m[i] / (1 - 0.9 ** step) / (Math.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8);
            g[i] = 0;
        }
    });
    if (round % 10 == 9) console.log('vuelta', round + 1, report(check));
}

let text = '#pragma once\n\n// pesos de la red que arma el arbol de borradores (DraftPlanner::judge), salen de tools/draftfit.mjs\ninline const float draftOddsTable[] = {\n';
for (let i = 0; i < COUNT; i += 12) text += '    ' + [...w.subarray(i, i + 12)].map(x => x.toFixed(5) + 'f').join(', ') + ',\n';
fs.writeFileSync(target, text + '};\n');
console.log('pesos', COUNT);
