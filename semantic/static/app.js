const $=id=>document.getElementById(id)
const paths={
brand:'M4 15V7Q4 4 7 4H16Q19 4 19 7V12Q19 15 16 15H9L4 19Z M9 18H16L21 21V10 M8 9H15',
match:'M10 13a5 5 0 0 0 7 0l4-4a5 5 0 0 0-7-7l-2 2M14 11a5 5 0 0 0-7 0l-4 4a5 5 0 0 0 7 7l2-2',
search:'M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0M16 16l6 6',
chart:'M3 3v17h18M8 15V9m5 6V4m5 11v-4',
edit:'M12 4H5Q3 4 3 6V19Q3 21 5 21H18Q20 21 20 19V12 M9 15l1-4 9-9 3 3-9 9z',
trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
swap:'M3 8h17l-5-5M21 16H4l5 5',
spark:'M10 3Q10 12 2 13Q10 14 10 22Q11 14 19 13Q11 12 10 3ZM19 2v6m-3-3h6'}
const icon=k=>'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round"><path d="'+paths[k]+'"/></svg>'
document.querySelectorAll('i').forEach(i=>i.innerHTML=icon(i.dataset.i))
const cases=[
['同义改写','银行卡预留手机号怎么修改？','如何更换银行卡绑定的手机号？','两句都想修改银行卡关联的手机号，预期相似。'],
['相反操作','如何开通自动还款？','如何关闭自动还款？','开通和关闭方向相反，预期不相似。观察字面重叠是否误导模型。'],
['实体差异','花呗额度怎么查？','借呗额度怎么查？','花呗和借呗是不同产品，预期不相似。'],
['否定表达','银行卡可以异地办理吗？','银行卡不可以异地办理吗？','两句都在确认能否异地办理，预期相似。否定词也可以表示反问。'],
['数字条件','花呗分三期的手续费是多少？','花呗分十二期的手续费是多少？','分期数不同，预期不相似。']]
const a=$('a'),b=$('b'),out=$('out'),pct=x=>(100*x).toFixed(2)+'%'
let version=0,searchVersion=0
function edit(){
 version++
 $('time').textContent=''
 out.textContent='点击「开始匹配」查看两个模型的判断。'
 for(const t of [a,b])t.nextElementSibling.textContent=t.value.length+' / 60'
 Array.from($('examples').children).forEach((btn,i)=>btn.classList.toggle('picked',a.value===cases[i][1]&&b.value===cases[i][2]))
}
function fill(x,y){a.value=x;b.value=y;edit()}
cases.forEach(([name,x,y])=>{
 const btn=document.createElement('button')
 btn.textContent=name;btn.onclick=()=>{fill(x,y);match()}
 $('examples').append(btn)
})
a.oninput=b.oninput=edit
$('clear').onclick=()=>{fill('','');a.focus()}
$('swap').onclick=()=>{fill(b.value,a.value);if(a.value&&b.value)match()}
function live(ok){
 $('status').textContent=ok?'模型在线':'连接异常'
 $('status').classList.toggle('live',ok)
}
async function api(path,body){
 let response,data
 try{
 response=await fetch('/api/'+path,{...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}),signal:AbortSignal.timeout(30000)})
 data=await response.json()
 }catch{live(false);throw Error('无法连接推理服务，请检查服务器和端口转发后重试。')}
 live(response.status<500)
 if(!response.ok)throw Error(data.error||'请求失败，请重试。')
 return data
}
function metric(title,s,t,second){
 const yes=s>=t
 return '<div class="metric '+(second?'second':'')+'"><div class="row"><strong>'+title+'</strong><em class="'+(yes?'':'no')+'">'+(yes?'相似':'不相似')+'</em></div><div class="row" style="margin-top:14px"><span class="value">'+pct(s)+'</span><small>判定阈值 '+pct(t)+'</small></div><div class="track"><span style="width:'+pct(s)+'"></span><u style="left:'+pct(t)+'"></u></div><small>'+(second?'根据共有字词计算余弦相似度':'结合上下文判断两个问题的意图')+'</small></div>'
}
async function match(){
 const x=a.value.trim(),y=b.value.trim(),v=++version
 if(!x||!y){out.textContent='请先填写两个问题。';(!x?a:b).focus();return}
 out.textContent='服务器正在计算两个模型的分数…'
 $('go').disabled=true
 try{
 const r=await api('match',{a:x,b:y})
 if(v!==version)return
 $('time').textContent='推理耗时 '+r.ms+' ms'
 const example=cases.find(c=>(c[1]===x&&c[2]===y)||(c[1]===y&&c[2]===x))
 out.innerHTML='<div class="metrics">'+metric('DSI-BERT',r.score,r.threshold,false)+metric('TF-IDF 基线',r.sim,r.cutoff,true)+'</div><div class="note">'+(example?'示例解读　'+example[3]+'<br>':'')+'模型分数达到各自阈值即判为相似。分数不代表预测正确率。</div><details><summary>这两个方法有什么区别？</summary><p>TF-IDF 比较单字和相邻双字的重合程度。DSI-BERT 将两个问题一起输入微调模型，用上下文表示做分类。此处使用 E4、随机种子 42，按输入顺序推理。可交换问题，观察模型对语序是否敏感。</p></details>'
 }catch(e){if(v===version)out.textContent=e.message}
 finally{$('go').disabled=false}
}
$('go').onclick=match
const titles=['中文问题语义匹配','FAQ 相似问题检索','实验结果分析']
const summaries=[$('desc').textContent,'输入一句口语化提问，在示例问题库中查找含义最接近的问法。','比较不同方法，观察训练数据量和表达方式对匹配结果的影响。']
function tab(n){
 document.querySelectorAll('nav button').forEach((t,i)=>t.classList.toggle('on',i===n))
 document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==n)
 document.querySelector('h1').textContent=titles[n];$('desc').textContent=summaries[n]
 if(n===2)loadStats()
 window.scrollTo(0,0)
}
document.querySelectorAll('nav button').forEach((t,i)=>t.onclick=()=>tab(i))
$('q').oninput=()=>{searchVersion++;$('hits').textContent=''}
$('q').onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('find').click()}
$('find').onclick=async()=>{
 const q=$('q').value.trim(),hits=$('hits'),v=++searchVersion
 if(!q){hits.textContent='请先输入问题。';return}
 hits.textContent='正在检索…'
 try{
 const r=await api('faq',{a:q})
 if(v!==searchVersion)return
 hits.textContent=r.items[0].score<r.threshold?'没有达到阈值的结果，以下为最接近的候选。':'点击任一候选，与原问题进行双模型对比。'
 r.items.forEach(({text,score},i)=>{
 const btn=document.createElement('button')
 btn.className='hit';btn.textContent=(i+1)+'　'+text
 const s=document.createElement('span');s.textContent=(score>=r.threshold?'相似 ':'低于阈值 ')+pct(score)+' →'
 btn.append(s);btn.onclick=()=>{tab(0);fill(q,text);match()};hits.append(btn)
 })
 }catch(e){if(v===searchVersion)hits.textContent=e.message}
}
const table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(String(r[0]).includes('DSI')?'accent':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
const card=(title,desc,content)=>'<article><h2><i>'+icon('chart')+'</i>'+title+'</h2><p>'+desc+'</p>'+content+'</article>'
async function loadStats(){
 try{
 const d=await api('stats')
 $('scope').textContent='DSI-BERT 逐对比较 '+d.count+' 个金融示例问题，按匹配分数返回前三项。'
 const names={E0:'BERT 基线 · E0',E4:'DSI-BERT · E4',E6:'对照模型 · E6'}
 const base=d.sizes.find(r=>r.model==='tfidf'&&+r.fraction===1)
 const values=r=>[r.accuracy,r.f1_match,r.macro_f1].map(pct)
 const rows=[['TF-IDF',...values(base)],...d.runs.map(r=>[names[r.group],...values(r)])]
 const probes=d.probes.filter(r=>r.model==='E4_s42').map(r=>[r.category,r.n,pct(d.probes.find(t=>t.model==='E0_s42'&&t.category===r.category).accuracy),pct(r.accuracy)])
 const sizes=d.sizes.filter(r=>r.model==='bert').map(r=>[100*r.fraction+'%',r.n_train,pct(d.sizes.find(t=>t.model==='tfidf'&&t.fraction===r.fraction).macro_f1),pct(r.macro_f1)])
 $('stats').innerHTML=card('模型对比','AFQMC 官方开发集共 4,316 对问题，作为本地测试集。神经模型采用种子 42、单向推理，未提交官方测试榜单。',table(['方法','准确率','相似类 F1','宏平均 F1'],rows)+'<div class="note">准确率统计整体答对的比例。相似类 F1 综合查准率和查全率，宏平均 F1 则给相似和不相似两类相同权重。</div>')+card('哪些表达容易误判？','在人工构造的挑战集上比较两种模型的准确率。样本量小，标签待独立复核。',table(['表达类型','题数','BERT','DSI-BERT'],probes))+card('训练数据越多越好吗？','原项目数据量实验，比较不同训练规模下的宏平均 F1。此处的 BERT 为原版基线，未使用 E4。',table(['训练比例','训练对数','TF-IDF','BERT'],sizes))
 }catch(e){$('stats').textContent=e.message}
}
fill(cases[0][1],cases[0][2]);loadStats();match()
