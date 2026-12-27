// Run from the repository root: node scripts/tests/test_drive_suggestions.cjs [report.csv ...]
'use strict';
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const vm = require('node:vm');

const filename = 'docs/drive_suggestions.html';
const html = readFileSync(filename, 'utf8');
// Run only the page's top-level parser. It must work without the DOM.
const source = html.match(/^function parseReport\(text\)\s*\{[\s\S]*?^\}/m);
assert.ok(source, 'Missing parseReport in '+filename);
const parse = vm.runInNewContext('('+source[0]+')', {}, {filename});

const columns = 'scene,bias_deg,delay_s,lookahead_m,max_trim_change_deg,start_s,candidates,trim_rad,suggested_trim_rad,rms_m,final_heading_error_deg,cost_m2,suggested_rms_m,suggested_final_heading_error_deg,suggested_cost_m2,gain_m2,is_best';
const keys = columns.split(',');
const unit = Math.PI/720;
// Hand-counted feasible grid points for [0.1°, 3°, 3°, 0°] after 4 s.
// The first second admits 0° through 3° plus the off-grid current value.
// The last second admits 0° through 6° because it has no successor.
const base = [Math.PI/1800,12*unit,12*unit,0];
const limited = base.map((u,i)=>['发卡弯',-1,4,8,3,4+i,[14,13,13,25][i],u,u,2,0,2,2,0,2,0,0]);
// Use the cosine identity for an independent check of the weighted cost.
function change(i, steps, rms, yaw, best) {
  const cost = rms*rms/2 + 64*(1-Math.cos(yaw*Math.PI/180));
  limited[i].splice(8,9,steps*unit,2,0,2,rms,yaw,cost,2-cost,best);
}
change(0,12,1,0,1);
change(1,10,0.5,10,0);
const free = [0.001,5e-13,24*unit,-24*unit].map((u,i)=>
  ['连续转弯',2,4,0,'',4+i,i===0?50:49,u,u,2,10,2,2,10,2,0,0]);
const body = rows=>rows.map(row=>row.join(',')).join('\n');
const browser = rows=>columns+'\n'+body(rows);
const name = '目录/a,"带引号"\r\nb.csv';
const quoted = '"'+name.replaceAll('"','""')+'"';
const batch = (...groups)=>'\uFEFFfile,'+columns+'\r\n'+groups.flat()
  .map(row=>quoted+','+row.join(',')).join('\r\n')+'\r\n';

const single = parse(browser(limited));
assert.equal(single.length,1);
assert.equal(single[0].file,'');
assert.equal(single[0].best,single[0].rows[0]);
assert.equal(single[0].best.trim_rad,base[0]);
assert.equal(single[0].rows[1].suggested_final_heading_error_deg,10);
const groups = parse(batch(limited,free,free));
assert.equal(groups.length,3);
assert.equal(groups[0].file,name);
assert.equal(groups[1].rows[0].max_trim_change_deg,0);
assert.equal(groups[1].best,null);
assert.equal(groups[2].best,null);
assert.notEqual(groups[1].rows,groups[2].rows);
assert.equal(parse(browser(free))[0].rows[1].candidates,49);

// Equal gains select the earliest editable second.
change(1,10,1,0,0);
assert.equal(parse(browser(limited))[0].best.start_s,4);
let failures = 0;
function reject(text) {
  assert.throws(()=>parse(text), /[\u3400-\u9fff]/);
  ++failures;
}
function invalid(key, value, index=0, rows=limited) {
  const altered = rows.map(row=>row.slice());
  altered[index][keys.indexOf(key)] = value;
  reject(browser(altered));
}
for (const text of ['', columns, browser([]), browser([limited[0]]), browser(limited.slice().reverse()),
  browser(limited.concat(limited)), browser(limited)+'\n\n', browser(limited)+',',
  browser(limited).replace('scene,bias_deg','"scene,bias_deg"'), batch(limited).replace(quoted,'"a"x'),
  batch(limited).replace(quoted,'changed.csv'), 'file,'+columns+'\n"unterminated']) reject(text);
for (const token of ['', 'NaN', '-Infinity', '1e999', '0x2', '1 2', '2,3']) invalid('rms_m',token);
for (const [key,value] of Object.entries({
  scene:'无此路线',bias_deg:0,delay_s:3.5,lookahead_m:1,max_trim_change_deg:2,start_s:5,
  candidates:13,trim_rad:13*unit,suggested_trim_rad:13*unit,rms_m:-2,final_heading_error_deg:181,
  cost_m2:1,suggested_rms_m:-1,suggested_final_heading_error_deg:5,suggested_cost_m2:0.1,
  gain_m2:0,is_best:0
})) invalid(key,value);
invalid('suggested_trim_rad',-unit); // Legal from zero but too far from the following 3°.
invalid('suggested_trim_rad',0.01); // Feasible but off-grid.
invalid('trim_rad',25*unit,2,free);
invalid('is_best',1,1);
invalid('is_best',1,0,free);
invalid('candidates',49,0,free);
invalid('suggested_trim_rad',unit,3,free); // A changed command needs an actual gain.
invalid('suggested_final_heading_error_deg',20,3,free); // Unchanged trim, even if d=0.
invalid('gain_m2',1,2);

// Independent two-edit history. The second edit trades a larger heading
// error for lower position RMS. The starting command need not be on-grid.
const historyColumns = 'scene,bias_deg,delay_s,lookahead_m,max_trim_change_deg,step,max_steps,status,start_s,from_trim_rad,to_trim_rad,rms_m,final_heading_error_deg,cost_m2,gain_m2,'+
  Array.from({length:8},(_,i)=>'trim_'+i+'_rad').join(',');
const historyKeys = historyColumns.split(',');
const setup = ['发卡弯',-1,4,8,3];
const cost = 0.125 + 64*(1-Math.cos(5*Math.PI/180));
const steps = [
  [...setup,0,2,'continue','','','',2,0,2,0,0,0,0,0,...base],
  [...setup,1,2,'continue',4,base[0],12*unit,1,0,0.5,1.5,0,0,0,0,12*unit,12*unit,12*unit,0],
  [...setup,2,2,'stable',5,12*unit,10*unit,0.5,5,cost,0.5-cost,0,0,0,0,12*unit,10*unit,12*unit,0]
];
function alterStep(i, changes, rows=steps) {
  return rows.map((row,j)=>row.map((value,k)=>i===j ? changes[historyKeys[k]] ?? value : value));
}
const historyCSV = rows=>historyColumns+'\n'+body(rows);
const historyBatch = (...plans)=>'\uFEFFfile,'+historyColumns+'\r\n'+plans.flat()
  .map(row=>quoted+','+row.join(',')).join('\r\n')+'\r\n';
const capped = alterStep(2,{status:'limit'});
const stable = alterStep(0,{status:'stable',max_steps:32,max_trim_change_deg:'',trim_7_rad:-24*unit}).slice(0,1);
const preview = parse(historyCSV(steps));
assert.equal(preview.length,1);
assert.equal(preview[0].file,'');
assert.equal(preview[0].iterative,true);
assert.equal(preview[0].rows.length,3);
for (const key of ['start_s','from_trim_rad','to_trim_rad']) assert.equal(preview[0].rows[0][key],null);
assert.equal(preview[0].rows[1].from_trim_rad,base[0]);
assert.equal(preview[0].rows[2].trim_5_rad,10*unit);
assert.equal(preview[0].rows[2].cost_m2,cost);
const histories = parse(historyBatch(stable,steps,capped,capped));
assert.equal(histories.length,4);
assert.equal(histories[0].rows[0].max_trim_change_deg,0);
assert.deepEqual(Array.from(histories,p=>p.rows.at(-1).status),['stable','stable','limit','limit']);
assert.ok(histories.every(p=>p.file===name && p.iterative));
assert.notEqual(histories[2].rows,histories[3].rows);
// A deterministic objective cannot decrease after revisiting the starting commands.
const cycle = alterStep(0,{trim_4_rad:0},alterStep(1,{from_trim_rad:0},
  alterStep(2,{start_s:4,trim_4_rad:0,trim_5_rad:12*unit,to_trim_rad:0})));
reject(historyCSV(cycle));
const zero = alterStep(2,{rms_m:0,final_heading_error_deg:0,cost_m2:0,gain_m2:0.5});
assert.equal(parse(historyCSV(zero))[0].rows[2].status,'stable');
reject(historyCSV(alterStep(2,{status:'limit'},zero)));

for (const rows of [steps.slice(1),steps.slice(0,2),steps.concat(steps),
  alterStep(0,{status:'limit'},stable),alterStep(0,{trim_7_rad:25*unit},stable)]) reject(historyCSV(rows));
reject(historyBatch(steps).replace(quoted,'another.csv'));
reject(historyCSV(steps).replace('trim_7_rad','trim_8_rad'));
// A near-duplicate of the current command is excluded from the search,
// even if the claimed gain is large.
const near = 12*unit-5e-13;
reject(historyCSV(alterStep(1,{from_trim_rad:near},alterStep(0,{trim_4_rad:near}))));
for (const [i, changes] of [
  [0,{step:1}],[1,{step:0}],[2,{step:3}],[2,{step:1.5}],
  [0,{status:'stable'}],[1,{status:'limit'}],[2,{status:'continue'}],[2,{status:'unknown'}],
  [0,{gain_m2:0.1}],[0,{start_s:4}],[0,{from_trim_rad:0}],[0,{to_trim_rad:0}],
  [0,{trim_0_rad:1e-13}],[1,{bias_deg:2}],[2,{max_steps:3}],[2,{max_trim_change_deg:''}],
  [2,{start_s:''}],[2,{start_s:3}],[2,{start_s:7}],[2,{from_trim_rad:''}],[2,{to_trim_rad:''}],
  [2,{from_trim_rad:0}],[2,{to_trim_rad:0}],[2,{trim_7_rad:unit}], // changed two seconds
  [2,{to_trim_rad:0.01,trim_5_rad:0.01}], // off-grid destination
  [2,{to_trim_rad:12*unit,trim_5_rad:12*unit}], // unchanged
  [1,{to_trim_rad:13*unit,trim_4_rad:13*unit}], // too far from zero
  [1,{to_trim_rad:-unit,trim_4_rad:-unit}], // too far from the following second
  [2,{cost_m2:'NaN'}],[2,{rms_m:-0.5}],[2,{final_heading_error_deg:0}],[2,{gain_m2:0}],
  [2,{rms_m:Math.sqrt(1-1e-10),final_heading_error_deg:0,cost_m2:0.5-5e-11,gain_m2:5e-11}],
  [2,{rms_m:1,final_heading_error_deg:0,cost_m2:0.5,gain_m2:0}],
  [2,{rms_m:2,final_heading_error_deg:0,cost_m2:2,gain_m2:-1.5}]
]) reject(historyCSV(alterStep(i,changes)));
for (const max_steps of [0,1.5,33]) reject(historyCSV(alterStep(0,{max_steps},stable)));
console.log('Drive report parser passed, including '+failures+' invalid inputs.');

for (const path of process.argv.slice(2)) {
  const plans = parse(readFileSync(path,'utf8'));
  if (plans[0].iterative) {
    let edits = 0, stable = 0, limit = 0;
    for (const plan of plans) {
      const {rows} = plan;
      assert.equal(rows[0].step,0);
      const end = rows.at(-1);
      assert.equal(end.step,rows.length-1);
      assert.ok(end.step<=end.max_steps);
      if (end.status==='stable') ++stable;
      else {
        assert.equal(end.status,'limit');
        assert.equal(end.step,end.max_steps);
        ++limit;
      }
      edits += end.step;
      rows.slice(1).forEach((row,i)=>{
        assert.equal(rows[i].status,'continue');
        assert.equal(row.step,i+1);
        assert.ok(row.cost_m2 < rows[i].cost_m2-1e-10);
        assert.ok(Math.abs(row.gain_m2-(rows[i].cost_m2-row.cost_m2))<=1e-10);
      });
    }
    console.log(JSON.stringify({path,plans:plans.length,edits,stable,limit}));
    continue;
  }
  let seconds = 0, candidates = 0, improved = 0;
  for (const plan of plans) {
    assert.equal(plan.rows.length,8-plan.rows[0].delay_s);
    seconds += plan.rows.length;
    if (plan.best) ++improved;
    for (const row of plan.rows) {
      assert.equal(row.is_best,Number(plan.best===row));
      assert.ok(row.gain_m2>=0 && row.gain_m2<=(plan.best?.gain_m2 || 0)+1.1e-10);
      candidates += row.candidates;
    }
  }
  console.log(JSON.stringify({path, plans:plans.length, seconds, candidates, improved}));
}
