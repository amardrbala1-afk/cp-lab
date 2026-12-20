"use strict";
const $ = id => document.getElementById(id);
const panes = {analogs:"التحليل والنظائر",maps:"مختبر الخرائط",forecast:"التوقعات",verify:"التحقق العلمي",data:"إدارة البيانات"};
const regions = {levant:"بلاد الشام",emed:"شرق المتوسط",europe:"أوروبا والبحر المتوسط",atlantic:"شمال الأطلسي وأوروبا",north:"النصف الشمالي",world:"العالم",custom:"إحداثيات مخصصة"};
const kinds = {actual:"القيم الفعلية",climatology:"المعدل المناخي",anomaly:"الشذوذ عن المعدل",standardized:"الشذوذ المعياري",accumulation:"الهطولات التراكمية",percent:"نسبة الهطول إلى المعدل",relative:"الانحراف المطري النسبي",percentile:"الرتبة المئينية",probability:"احتمال تجاوز العتبة",spread:"تشتت النظائر",comparison:"الفرق بين فترتين مناخيتين"};
const sources = {r1:"NCEP/NCAR R1",r2:"NCEP/DOE R2",wb2:"WeatherBench 2 · ERA5",ersst:"NOAA ERSSTv5"};
const pressure = new Set(["air","uwnd","vwnd","hgt","shum","rhum","pv"]);
let catalog, ranking, verification, physics = [], pane = "maps", generation = 0;
let base = localStorage.getItem("cplab.api") || "";
const picked = () => ranking?.rows.filter(r=>r.weight>0).map(r=>({start:r.start,weight:r.weight})) || [];
function el(tag, content, cls) {
  const n = document.createElement(tag);
  if(content !== undefined) n.textContent = content;
  if(cls) n.className = cls;
  return n;
}
function opts(node, items) {
  node.replaceChildren(...Object.entries(items).map(([id,s])=>new Option(s,id)));
}
function msg(s="", error=false) {
  $("notice").textContent=s;
  $("notice").className=error?"error":"";
}
function showPane(id) {
  pane=id;
  document.querySelectorAll("[data-pane]").forEach(n=>{n.hidden=n.dataset.pane!==id;});
  $("workstation").hidden=id==="data";
  for(const b of $("tabs").children) b.setAttribute("aria-current",b.dataset.tab===id?"page":"false");
  msg();
}
function number(id, optional=false) {
  if(!$(id).value.trim()) {
    if(optional) return null;
    throw Error("أكمل الحقل «"+($(id).closest("label")?.firstChild.textContent.trim()||id)+"»");
  }
  const n=Number($(id).value);
  if(!Number.isFinite(n)) throw Error("قيمة رقمية غير صالحة");
  return n;
}
function dateValue(id) {
  if(!$(id).value) throw Error("حدد "+$(id).closest("label").firstChild.textContent.trim());
  return $(id).value;
}
function list(s) { return s.trim().split(/[\s,،;]+/).filter(Boolean); }
function span(a,b){return {first:number(a),last:number(b)};}
function options(group, fields) {
  for(const [id,label,values,initial] of fields) {
    const l=el("label",label), n=el(typeof values==="object"?"select":"input");
    n.id=id;
    if(typeof values==="object") opts(n,values); else {n.type=values;if(values==="number")n.step="any";}
    if(initial!==undefined)n.value=initial;
    l.append(n);$(group).append(l);
  }
}
function columns(table, headers, rows) {
  const shell=el("div",undefined,"scroll"), t=el("table"), head=el("thead"), tr=el("tr"), body=el("tbody");
  for(const h of headers) tr.append(el("th",h));
  head.append(tr); t.append(head,body);
  for(const values of rows) {
    const row=el("tr");
    for(const x of values){const cell=el("td");if(x instanceof Node)cell.append(x);else cell.textContent=x??"—";row.append(cell);}
    body.append(row);
  }
  shell.append(t);table.append(shell);
}
function expandable(title,child){const d=el("details");d.append(el("summary",title),child);return d;}
function pretty(n,d=3){return n==null?"—":Number(n).toLocaleString("en",{maximumFractionDigits:d,useGrouping:false});}
function showStats(node, records) {
  const box=el("div",undefined,"stats");
  for(const [label,v] of records){const cell=el("div",undefined,"stat");cell.append(el("small",label),el("strong",v));box.append(cell);}
  node.append(box);
}
function clearVisuals() {
  for(const id of ["mapResult","forecastResult","diagResult"]) $(id).replaceChildren();
  $("mapEmpty").hidden=false;
}
function invalidate(scope) {
  generation++;msg();clearVisuals();
  if(scope==="rank" || scope==="all"){ranking=null;$("coverageResult").replaceChildren();$("rankResult").replaceChildren();renderChosen();}
  if(scope!=="member"){verification=null;$("verifyResult").replaceChildren();}
}
async function raw(path, config={}) {
  const r=await fetch(base+path,{cache:"no-store",...config});
  if(!r.ok){
    const obj=await r.json().catch(()=>({}));
    const detail=Array.isArray(obj.detail)?obj.detail.map(x=>x.loc.slice(1).join(".")+" "+x.msg).join(" · "):obj.detail;
    throw Error(detail||"HTTP "+r.status);
  }
  return r.json();
}
async function job(path, body, done) {
  const revision=++generation;
  msg("جارٍ تنفيذ الطلب على الخادم العلمي…");
  try {
    const {id}=await raw(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    while(revision===generation){
      const result=await raw("/api/jobs/"+id);
      if(revision!==generation) return;
      if(result.state==="failed")throw Error(result.error);
      if(result.state==="done"){msg("اكتمل الحساب.");done(result.result);return;}
      await new Promise(resolve=>setTimeout(resolve,700));
    }
  } catch(e){if(revision===generation)msg(e.message,true);}
}
function indexWeights(){
  const result={};
  for(const row of $("indices").children)if(row.querySelector("[type=checkbox]").checked)
    result[row.dataset.key]=Number(row.querySelector("[type=number]").value);
  return result;
}
function setIndices(values={}){
  for(const row of $("indices").children){
    const key=row.dataset.key;
    row.querySelector("[type=checkbox]").checked=Object.hasOwn(values,key);
    row.querySelector("[type=number]").value=values[key]??1;
  }
}
function loadIndexControls(){
  $("indices").replaceChildren();
  for(const k of Object.keys(catalog.indices)){
    const row=el("div",undefined,"chip"), check=el("input"), weight=el("input"), label=el("label",k==="NINO34"?"ENSO":k);
    check.type="checkbox";check.id="idx-"+k;label.htmlFor=check.id;weight.type="number";weight.min=0;weight.step=".1";weight.value=1;weight.setAttribute("aria-label","وزن "+k);
    row.dataset.key=k;row.append(check,label,weight);$("indices").append(row);
  }
}
async function connect(){
  const data=await raw("/api/catalog");
  if(!data.indices||!data.sources) throw Error("الاستجابة ليست فهرس CP-LAB");
  catalog=data;
  opts($("source"),Object.fromEntries(Object.keys(data.sources).map(s=>[s,sources[s]||s])));
  fields();loadIndexControls();
}
function fields(){
  const old=$("field").value||"slp";
  const available=catalog?.sources[$("source").value]||[];
  opts($("field"),Object.fromEntries(available.map(k=>[k,catalog.fields[k]])));
  if(available.includes(old)) $("field").value=old;
  $("level").disabled=!pressure.has($("field").value);
}
function sync(){
  $("level").disabled=!pressure.has($("field").value);
  $("coordinates").hidden=$("region").value!=="custom";
  const k=$("kind").value, use=!["climatology","comparison"].includes(k);
  $("comparison").hidden=k!=="comparison";$("thresholdBox").hidden=k!=="probability";
  $("manualBox").hidden=!use||$("selection").value!=="manual";$("rankedBox").hidden=!use||$("selection").value!=="ranked";
}
function grid(){
  if(!catalog)throw Error("اضبط اتصال الخادم العلمي في إدارة البيانات");
  return {source:$("source").value,field:$("field").value,level:$("level").disabled?null:number("level"),
    bounds:$("region").value==="custom"?["west","east","south","north"].map(x=>number(x)):catalog.regions[$("region").value],stride:number("stride")};
}
function experiment(){
  return {issue:dateValue("issue"),target:dateValue("target"),horizon:$("horizon").value,archive:span("archiveFirst","archiveLast"),
    indices:indexWeights(),physical:physics,count:number("count"),minimum:number("minimum"),metric:$("metric").value,weighting:$("weighting").value,
    search_days:number("searchDays"),daily_window:number("days"),monthly_window:number("monthsWindow"),lag:number("lag"),month_lag:number("monthLag"),
    physical_days:number("physicsDays"),exclude:list($("exclude").value).map(Number),forecast_indices:list($("futureKeys").value)};
}
function manualMembers(target){
  return list($("manual").value).map(token=>{
    const parts=token.split(":"), date=parts[0], weight=Number(parts[1]??1);
    if(parts.length>2||!(/^(\d{4}|\d{4}-\d{2}-\d{2})$/).test(date)||!Number.isFinite(weight)||weight<0)throw Error("تحقق من صيغة سنوات النظائر وأوزانها");
    let start=date;
    if(date.length===4){start=date+target.slice(4);if(start.endsWith("02-29")&&new Date(start+"T12:00:00Z").getUTCDate()!==29)start=date+"-02-28";}
    return {start,weight};
  });
}
function composition(override){
  const target=dateValue("target"), kind=override||$("kind").value;
  const members=["climatology","comparison"].includes(kind)?[]:$("selection").value==="manual"?manualMembers(target):picked();
  return {...grid(),target,horizon:$("horizon").value,baseline:span("baseFirst","baseLast"),members,kind,
    other:kind==="comparison"?span("otherFirst","otherLast"):null,threshold:kind==="probability"?number("threshold"):null,
    blend:number("blend")/100,projection:$("projection").value,width:number("width"),height:number("height")};
}
function renderChosen(){
  $("rankedBox").textContent=ranking?"النظائر ذات الوزن الموجب: "+picked().map(r=>r.start).join("، "):"احسب النظائر واعتمد أوزانها في قسم التحليل.";
}
function editPhysics(){
  const box=$("physics");box.replaceChildren();
  physics.forEach((f,i)=>{
    const line=el("div",undefined,"actions"),w=el("input"),del=el("button","إزالة");
    w.type="number";w.value=f.weight;w.min=0;w.style.width="80px";w.setAttribute("aria-label","وزن الحقل");
    w.oninput=()=>{f.weight=Number(w.value);};del.onclick=()=>{physics.splice(i,1);invalidate("rank");editPhysics();};
    line.append(el("span",f.source+" · "+f.field+" "+(f.level||"")+" · "+f.bounds.join("/")),w,del);box.append(line);
  });
}
function presentRanking(r){
  ranking=r;const box=$("rankResult");box.replaceChildren();renderChosen();
  box.append(el("h3","النظائر المعتمدة"),el("p",r.definition+" · "+r.complete+" حالة مكتملة من "+r.examined));
  const rows=r.rows.map((m,i)=>{
    const w=el("input"), del=el("button","حذف");w.type="number";w.min=0;w.step="any";w.value=m.weight;
    w.setAttribute("aria-label","وزن النظير "+m.start);w.oninput=()=>{m.weight=Number(w.value);invalidate("member");renderChosen();};
    del.onclick=()=>{r.rows.splice(i,1);invalidate("member");presentRanking(r);};
    const component=el("div");
    columns(component,["المتنبئ","المسافة","ارتباط النمط"],Object.entries(m.components||{}).map(([k,v])=>[k,pretty(v),pretty(m.correlation?.[k])]));
    return [m.issue||"يدوي",m.start,pretty(m.similarity),pretty(m.distance),w,expandable("التفاصيل",component),del];
  });
  columns(box,["تاريخ النظير","بداية الهدف","التشابه %","المسافة","الوزن","المطابقة",""],rows);
  const line=el("div",undefined,"actions"),d=el("input"),w=el("input"),add=el("button","إضافة نظير يدوي");d.type="date";w.type="number";w.min=0;w.value=1;
  d.setAttribute("aria-label","تاريخ النظير المضاف");w.setAttribute("aria-label","وزن النظير المضاف");
  add.onclick=()=>{if(!d.value||!(Number(w.value)>0)||r.rows.some(m=>m.start===d.value)){msg("أدخل تاريخًا فريدًا ووزنًا موجبًا",true);return;}
    r.rows.push({start:d.value,weight:Number(w.value)});invalidate("member");presentRanking(r);};
  line.append(d,w,add);box.append(line);
  if(Object.keys(r.reference).length){const details=el("div");columns(details,["المؤشر","المتوسط","الميل لكل خطوة","استمرارية الطور"],Object.entries(r.reference).map(([k,v])=>[k,pretty(v.mean),pretty(v.slope),pretty(v.persistence)]));box.append(expandable("تفاصيل الحالة المرجعية",details));}
  if(r.dropped.length)box.append(el("p","استُبعد للترابط العالي: "+r.dropped.join("، ")));
}
function showMap(r){
  const box=$("mapResult");box.replaceChildren();$("mapEmpty").hidden=true;
  const img=el("img",undefined,"map");img.src=base+r.image;img.alt="الخريطة المحسوبة للحقل والفترة المحددين";
  const download=el("a","تنزيل PNG","download");download.href=img.src;download.download="climate-planet.png";download.target="_blank";download.rel="noopener";
  box.append(img,download);showStats(box,[["الخلايا الصالحة",r.cells],["أدنى قيمة",pretty(r.minimum)+" "+r.unit],["أعلى قيمة",pretty(r.maximum)+" "+r.unit]]);
  const meta=el("pre",JSON.stringify({source:r.source,...r.settings},null,2));box.append(expandable("المدخلات ومصدر الشبكة",meta));
}
function showForecast(r){
  const box=$("forecastResult"),s=r.regional,u=r.unit;box.replaceChildren();box.append(el("h3","التوقع الإقليمي"));
  showStats(box,[["القيمة المتوقعة",pretty(s.mean)+" "+u],["الشذوذ",pretty(s.anomaly)+" "+u],["المجال المئيني 10–90",pretty(s.lower)+" … "+pretty(s.upper)+" "+u],
  ["أقل من الثلث الأدنى",pretty(100*s.below,1)+"%"],["أعلى من الثلث الأعلى",pretty(100*s.above,1)+"%"]]);
  if(s.exceed!==null)box.append(el("p","احتمال تجاوز "+pretty(s.threshold)+" "+u+" = "+pretty(100*s.exceed,1)+"%"));
  const k=r.historical_skill;box.append(el("p",k?"المهارة المستقلة لهذه الإعدادات: CRPSS = "+pretty(k.CRPSS)+" · عدد الحالات "+k.n:"الثقة غير مقيسة لهذه التوليفة من المدخلات والنظائر."));
}
function applyVerification(r){
  const cfg=r.settings;
  if(cfg){$("metric").value=cfg.metric;setIndices(cfg.indices);physics=cfg.physical;editPhysics();$("archiveFirst").value=cfg.archive.first;$("archiveLast").value=cfg.archive.last;
    $("futureKeys").value=cfg.forecast_indices.join(", ");$("selection").value="ranked";sync();
    job("/api/analogs",cfg,a=>{presentRanking(a);showPane("analogs");});
  } else {
    $("blend").value=100;$("kind").value="climatology";$("selection").value="manual";
    // A climatological forecast has no analogs.
    $("manual").value="";sync();showPane("forecast");
  }
}
function showVerification(r){
  verification=r;const box=$("verifyResult");box.replaceChildren();
  box.append(el("h3","اختيار المعايرة: "+r.selected));
  if(r.selected!=="climate" && r.test[r.selected].CRPSS<=0)
    box.append(el("p","حقق المرجع المناخي CRPS مساويًا أو أفضل في الاختبار المستقل. لا تثبت هذه التجربة تحسنًا احتماليًا للطريقة المختارة."));
  const keys=["n","RMSE","MAE","Bias","AC","BS","BSS","CRPS","CRPSS","MSESS"];
  for(const [title,data] of [["الاختبار المستقل",r.test],["المعايرة",r.calibration]]){
    const div=el("div");columns(div,["الطريقة",...keys],Object.entries(data).map(([n,s])=>[n,...keys.map(k=>pretty(s[k]))]));
    if(title==="المعايرة")box.append(expandable(title,div));else box.append(el("h3",title),div);
  }
  const rel=el("div");columns(rel,["عدد الحالات","الاحتمال المتوقع","التكرار المرصود"],r.test[r.selected].reliability.map(v=>[v.count,pretty(v.probability),pretty(v.frequency)]));
  box.append(expandable("موثوقية احتمالات الثلث الأعلى",rel));
  const cases=el("div");columns(cases,["الإصدار","الهدف","المتوقع","المرصود"],r.cases.map(c=>[c.issue,c.target,pretty(c.mean),pretty(c.observed)]));box.append(expandable("حالات الاختبار",cases));
  const exclude=el("div");columns(exclude,["السنة","الشهر","السبب"],[...r.excluded_calibration,...r.excluded_test].map(c=>[c.year,c.month,c.reason]));box.append(expandable("حالات مستبعدة",exclude));
  if(r.selected!=="climate"){
    const ref=el("button","استخدام المرجع المناخي");ref.onclick=()=>applyVerification({...r,settings:null});box.append(ref);
  }
  const apply=el("button","تجربة طريقة المعايرة للتوقع");apply.onclick=()=>applyVerification(r);box.append(apply);
}
function safeClick(id,action){$(id).onclick=async()=>{try{await action();}catch(e){msg(e.message,true);}};}

for(const [id,title] of Object.entries(panes)){const b=el("button",title);b.dataset.tab=id;b.onclick=()=>showPane(id);$("tabs").append(b);}
opts($("region"),regions);opts($("kind"),kinds);$("kind").value="anomaly";
options("rankOptions",[
 ["count","عدد النظائر","number",8],["minimum","أدنى تشابه %","number",0],["metric","طريقة المطابقة",{rmse:"مسافة المتوسطات",mae:"الفرق المطلق",trajectory:"المسار الزمني",adaptive:"الأنظمة الجوية وإزالة الترابط"},"trajectory"],
 ["weighting","وزن النظائر",{kernel:"غاوسي",inverse:"عكسي",equal:"متساوٍ"}],["searchDays","نافذة البحث ± يوم","number",0],["days","طول السجل اليومي","number",14],
 ["monthsWindow","طول السجل الشهري","number",3],["lag","تأخر يومي","number",0],["monthLag","تأخر شهري","number",0],["physicsDays","أيام المطابقة الفيزيائية","number",3],
 ["exclude","سنوات مستبعدة","text"],["futureKeys","مؤشرات بتوقعات مؤرشفة عند الإصدار","text"]]);
options("mapOptions",[["projection","الإسقاط",{plate:"جغرافي",lambert:"لامبرت",robinson:"روبنسون"}],["stride","خطوة أخذ عينات الشبكة","number",1],
 ["width","عرض PNG بالبكسل","number",1350],["height","ارتفاع PNG بالبكسل","number",1080],["blend","مساهمة المناخ %","number",0]]);
options("verifyOptions",[["calFirst","بداية المعايرة","number"],["calLast","نهاية المعايرة","number"],["testFirst","بداية الاختبار","number"],["testLast","نهاية الاختبار","number"]]);
safeClick("addPhysical",()=>{physics.push({...grid(),weight:1});invalidate("rank");editPhysics();});
function showCoverage(report) {
  const box=$("coverageResult");
  box.replaceChildren();
  if (!report.rows.length) {
    box.append(el("p","لم تُحدّد مؤشرات رصدية. تُفحص الحقول المكانية عند الحساب."));
    return;
  }
  box.append(el("h3",report.ready?"اكتملت سجلات المؤشرات المطلوبة":"توجد فجوات في سجلات المؤشرات"));
  const format=(day,daily)=>daily?day:day.slice(0,7);
  columns(box,["المؤشر","من","حتى","آخر رصد","عدد القيم المفقودة"],report.rows.map(r=>[
    r.key,format(r.first,r.daily),format(r.last,r.daily),format(r.available,r.daily),
    r.missing.length?expandable(String(r.missing.length),el("span",r.missing.map(d=>format(d,r.daily)).join("، "))):"0"
  ]));
  if (report.ready) return;
  const {lag,month_lag}=report.suggested;
  if (lag===null || month_lag===null) {
    box.append(el("p","لا توجد نافذة مكتملة ضمن حدود التأخير. حدّث الأرشيف أو راجع المؤشرات المختارة."));
    return;
  }
  const labels=[];
  if (lag!==undefined) labels.push("التأخر اليومي إلى "+lag);
  if (month_lag!==undefined) labels.push("التأخر الشهري إلى "+month_lag);
  const apply=el("button","ضبط "+labels.join(" و"));
  apply.id="useCoverage";
  box.append(el("p","يبقى تاريخ الإصدار ثابتاً. يسري التأخير على المقارنة التاريخية أيضاً، ويشمل التأخير اليومي الحقول المكانية."),apply);
  apply.onclick=()=>{
    if(lag!==undefined) $("lag").value=lag;
    if(month_lag!==undefined) $("monthLag").value=month_lag;
    $("rankOptions").closest("details").open=true;
    $("checkCoverage").click();
  };
}
async function preflight(calculate) {
  invalidate("rank");
  const cfg=experiment(), revision=generation;
  if(Object.values(cfg.indices).some(w=>w>0)||!calculate) {
    const report=await raw("/api/indices/coverage",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(cfg)});
    if(generation!==revision) return;
    showCoverage(report);
    if(!report.ready || !calculate) return;
  }
  return job("/api/analogs",cfg,r=>{presentRanking(r);$("selection").value="ranked";sync();});
}
safeClick("checkCoverage",()=>preflight(false));
safeClick("calc",()=>preflight(true));
safeClick("generate",()=>{clearVisuals();return job("/api/maps",composition(),showMap);});
safeClick("predict",()=>{clearVisuals();const cfg=composition("actual");cfg.threshold=number("forecastThreshold",true);
 return job("/api/forecast",{issue:dateValue("issue"),product:cfg,evidence:verification?.id},showForecast);});
safeClick("verify",()=>{verification=null;$("verifyResult").replaceChildren();return job("/api/verify",{experiment:experiment(),grid:grid(),baseline:span("baseFirst","baseLast"),
 calibration:span("calFirst","calLast"),testing:span("testFirst","testLast"),months:list($("months").value).map(Number),blend:number("blend")/100},showVerification);});
safeClick("diagnose",()=>{const box=$("diagResult");box.replaceChildren();return job("/api/diagnostics",{grid:grid(),start:dateValue("diagStart"),end:dateValue("diagEnd")},rows=>{
 if(!rows.length){box.append(el("p","يتوفر التشخيص للضغط السطحي أو Z500 أو الرياح الغربية عند 300 و10 hPa."));return;}columns(box,["النظام","الحالة","التشخيص","القياسات"],rows.map(r=>[r.label,r.status,r.detail,JSON.stringify(r.metrics)]));});});
function dataTable(head,rows){const b=$("dataResult");b.replaceChildren();columns(b,head,rows);}
safeClick("regional",async()=>{
  const info=await raw("/api/catalog");
  dataTable(["المصدر","الحقل","أول شهر","آخر شهر","عدد الأشهر","أبعاد الشبكة","الوحدة"],
    info.bundled_grids.map(r=>[r.grid.source.toUpperCase(),info.fields[r.grid.field]+(r.grid.level?" "+r.grid.level+" hPa":""),
       r.start.slice(0,7),r.end.slice(0,7),r.steps,r.shape.slice(1).join(" × "),r.unit]));
  $("dataResult").prepend(el("p","نسخة شهرية مرفقة للمنطقة من 32 إلى 43 شرقاً ومن 28 إلى 39 شمالاً. "+
    (info.noaa_offline?"يستخدم المحرك الشبكات المحفوظة أولاً ثم المرفقة.":"الجلب المباشر لشبكات NOAA مفعّل. قد تختلف تغطية المصدر عن النسخة المرفقة.")));
});
safeClick("inventory",async()=>{
  const fresh=await raw("/api/catalog");
  catalog=fresh;
  dataTable(["المؤشر","التواتر","البداية","آخر رصد","اكتمال السجل %","الفجوات","وقت الجلب UTC","المصدر"],
    Object.entries(fresh.indices).map(([k,v])=>[k,v.daily?"يومي":"شهري",v.start,v.end,
      pretty(v.completeness,2),v.missing,v.retrieved_at?.slice(0,16).replace("T"," ")||"غير مسجّل",
      expandable(v.warning?"تنبيه":"تفاصيل",el("p",[v.warning,v.source].filter(Boolean).join(" · ")))]));
});
safeClick("probe",()=>job("/api/sources/probe",{},rows=>dataTable(["المصدر","حالة الوصول","الفحص","وقت UTC"],rows.map(r=>[r.label,r.status,r.detail,r.checked_at]))));
safeClick("refresh",()=>job("/api/indices/refresh",{},rows=>{
  invalidate("rank");
  const failed=rows.filter(r=>r.status==="error").length;
  msg(failed?"تعثّر تحديث "+failed+" من "+rows.length+" مصادر. احتفظنا بالسجلات السابقة.":"اكتمل فحص المصادر. راجع تاريخ آخر رصد لكل سلسلة.",failed>0);
  dataTable(["المصدر","الحالة","آخر رصد بالمجموعة","التفاصيل"],rows.map(r=>[r.id,r.status==="error"?"تعثّر":"تم",r.end||"—",r.detail]));
}));
safeClick("connect",async()=>{const s=$("endpoint").value.trim().replace(/\/$/,"");if(s&&!/^https?:\/\//i.test(s))throw Error("أدخل عنوان HTTP أو HTTPS كاملاً");base=s;invalidate("all");await connect();localStorage.setItem("cplab.api",base);msg("تم الاتصال بالخادم.");});
document.addEventListener("input",e=>{
 const n=e.target;if(!n.matches("input,textarea,select")||n.closest("#rankResult")||n.id==="endpoint")return;
 const rankInputs=n.closest('[data-pane="analogs"]')||["issue","target","horizon"].includes(n.id);
 invalidate(rankInputs?"rank":(["manual","selection","kind","threshold","projection","width","height","forecastThreshold"].includes(n.id)?"member":"product"));
 if(n.id==="source")fields();sync();
});
safeClick("save",()=>{const controls={};for(const n of document.querySelectorAll("input[id],select[id],textarea[id]"))if(!n.closest("#indices")&&n.id!=="endpoint")controls[n.id]=n.value;
 localStorage.setItem("cplab.project",JSON.stringify({controls,physics,indices:indexWeights(),ranking,pane}));msg("حُفظ المشروع في هذا المتصفح.");});
safeClick("restore",()=>{const s=JSON.parse(localStorage.getItem("cplab.project"));if(!s||!catalog)throw Error("تعذرت استعادة مشروع محفوظ");invalidate("all");
 $("source").value=s.controls.source;fields();for(const [id,v] of Object.entries(s.controls))if($(id))$(id).value=v;physics=s.physics;editPhysics();setIndices(s.indices);if(s.ranking)presentRanking(s.ranking);sync();showPane(s.pane);msg("استُعيد المشروع.");});
$("reset").onclick=()=>location.reload();
$("endpoint").value=base;showPane("maps");sync();
connect().catch(()=>msg("تعذر الاتصال بالمحرك. افتح إدارة البيانات واضبط عنوان خدمة FastAPI.",true));
