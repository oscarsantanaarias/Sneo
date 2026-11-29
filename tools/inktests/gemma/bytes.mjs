import { openSync, readSync } from 'fs'
const fd = openSync(process.argv[2], 'r')
const buf = Buffer.alloc(96 << 20)
readSync(fd, buf, 0, buf.length, 0)
let o = 4
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v }
const u64 = () => { const v = buf.readBigUInt64LE(o); o += 8; return v }
const str = () => { const n = Number(u64()); const s = buf.toString('utf8', o, o + n); o += n; return s }
u32(); const nTensors = Number(u64()), nKv = Number(u64())
const readVal = (t) => {
  switch(t){
    case 0: case 1: case 7: return o++
    case 2: case 3: return o += 2
    case 4: case 5: case 6: return o += 4
    case 8: return str()
    case 9: { const et = u32(); const n = Number(u64()); for(let i = 0; i < n; i++) readVal(et); return 0 }
    default: return o += 8
  }
}
for(let i = 0; i < nKv; i++){ str(); readVal(u32()) }
// bytes por peso de cada tipo ggml
const per = {0:4, 1:2, 2:18/32, 3:20/32, 6:22/32, 7:24/32, 8:34/32, 10:84/256, 11:110/256, 12:144/256, 13:176/256, 14:210/256, 15:292/256, 16:66/256, 17:74/256, 18:98/256, 19:50/256, 20:18/32, 21:110/256, 22:82/256, 23:136/256, 29:56/256, 30:2}
const names = {0:'F32',1:'F16',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16'}
let head = 0, dense = 0, experts = 0, norms = 0, embed = 0
const byType = {}
for(let i = 0; i < nTensors; i++){
  const name = str(), nd = u32(), dims = []
  for(let d = 0; d < nd; d++) dims.push(Number(u64()))
  const t = u32(); o += 8
  const elems = dims.reduce((a, b) => a * b, 1)
  const bytes = elems * (per[t] ?? 0)
  byType[names[t] || t] = (byType[names[t] || t] || 0) + bytes
  if(name === 'token_embd.weight') { embed = bytes; head = bytes }
  else if(name === 'output.weight') head = bytes
  else if(/_exps\./.test(name)) experts += bytes
  else if(t === 0) norms += bytes
  else dense += bytes
}
const mb = v => (v / 1048576).toFixed(0)
const expertsPerLayer = experts / 1048576
console.log(`total ${(( dense + experts + norms + embed) / 1073741824).toFixed(2)} GB`)
console.log(`  tabla de tokens / cabeza : ${mb(head)} MB`)
console.log(`  denso (atencion + mlp)   : ${mb(dense)} MB`)
console.log(`  expertos (todos)         : ${mb(experts)} MB`)
console.log(`  normas f32               : ${mb(norms)} MB`)
console.log(`  por tipo: ${Object.entries(byType).map(([k,v]) => k + ' ' + mb(v) + ' MB').join(', ')}`)
