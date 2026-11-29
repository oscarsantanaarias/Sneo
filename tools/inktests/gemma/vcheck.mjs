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
const names = new Set()
const dimsOf = {}
for(let i = 0; i < nTensors; i++){
  const name = str(), nd = u32(), dims = []
  for(let d = 0; d < nd; d++) dims.push(Number(u64()))
  u32(); o += 8
  names.add(name); dimsOf[name] = dims
}
const layers = new Set([...names].map(n => n.match(/^blk\.(\d+)\./)?.[1]).filter(Boolean).map(Number))
const sinV = [], conV = []
for(const l of [...layers].sort((a,b)=>a-b)){
  (names.has(`blk.${l}.attn_v.weight`) ? conV : sinV).push(l)
}
console.log(`capas ${layers.size}`)
console.log(`con attn_v (${conV.length}): ${conV.join(' ')}`)
console.log(`SIN attn_v (${sinV.length}): ${sinV.join(' ')}`)
for(const l of sinV.slice(0,2)) console.log(`  blk.${l}: ${[...names].filter(n=>n.startsWith(`blk.${l}.`)).sort().join(', ')}`)
