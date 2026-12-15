const $=id=>document.getElementById(id), all=q=>Array.from(document.querySelectorAll(q));
const icons={
 logo:'<path d="M3 6.5 12 2l9 4.5-9 4.6zM3 11.5l9 4.5 9-4.5M3 16.6l9 4.6 9-4.6" stroke-width="2.4"/>',
 film:'<rect x="2" y="4" width="20" height="16" rx="3"/><path d="M7 4v16M17 4v16M2 9h5m10 0h5M2 15h5m10 0h5"/>',
 captions:'<rect x="2" y="4" width="20" height="16" rx="4"/><path d="M6 11h4m4 0h4M6 15h2m4 0h6"/>',
 link:'<path d="M10 13a5 5 0 0 0 7 .5l4-4a5 5 0 0 0-7-7l-2 2M14 11a5 5 0 0 0-7-.5l-4 4a5 5 0 0 0 7 7l2-2"/>',
 arrow:'<path d="M4 12h16m-7-7 7 7-7 7"/>',up:'<path d="M12 20V4m-7 7 7-7 7 7"/>',
 youtube:'<rect x="1" y="4" width="22" height="16" rx="5" stroke="none" fill="currentColor"/><path d="m10 9 5 3-5 3z" fill="#171514" stroke="#171514"/>',
 upload:'<path d="M4 15v5h16v-5M12 16V3m-5 5 5-5 5 5"/>',
 download:'<path d="M4 16v4h16v-4M12 15V3m-5 7 5 5 5-5"/>',
 sliders:'<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
 refresh:'<path d="M20 10a8 8 0 1 0-1 7M20 4v6h-6"/>',
 play:'<path fill="currentColor" d="m7 4 13 8-13 8z"/>',
 wave:'<path stroke-width="2" d="M2 10v4m4-8v12m4-16v20m4-14v8m4-11v14m4-9v4"/>',
 scissors:'<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M8 8 21 21M8 16 21 3"/>',
 phone:'<rect x="5" y="2" width="14" height="20" rx="3"/><path d="M11 18h2"/>',
 spark:'<path d="m10 4 2.5 7.5L20 14l-7.5 2.5L10 23l-2.5-6.5L1 14l6.5-2.5zM19 1v6m-3-3h6"/>'
};
function icon(k){return '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'+icons[k]+'</svg>'}
all('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
for(let i=0;i<6;i++){
 const n=i%3,right=i>=3,x=[140,60,185][n],y=[42,120,198][n],b=89+31*n;
 const path='M'+x+' '+y+' H'+(290+n*40)+' L'+(290+n*40+Math.abs(b-y))+' '+b+' H550';
 const node=document.createElement('div');node.className='node';
 node.style.cssText='left:'+((right?1100-x:x)/11)+'%;top:'+y/2.4+'%';
 node.innerHTML=icon(['film','wave','scissors','captions','phone','spark'][i]);
 $('lines').parentNode.append(node);
 $('lines').innerHTML+='<g fill="none" transform="'+(right?'translate(1100 0) scale(-1 1)':'')+'"><path stroke="#583523" opacity=".68" d="'+path+'"/><path class="flow" stroke="#ff6324" stroke-width="1.6" style="filter:drop-shadow(0 0 4px #ff541b);animation-delay:-'+(i*1.39)+'s;animation-direction:'+(right?'reverse':'normal')+'" pathLength="100" d="'+path+'"/></g>';
}
function paint(){
 const c=$('dust'),w=c.width=c.clientWidth,h=c.height=c.clientHeight,ctx=c.getContext('2d');
 for(let i=0;i<w*1.4;i++){
 const x=Math.random(),y=Math.random(),r=Math.random();
 ctx.fillStyle='rgba(255,166,112,'+(r*.38)+')';ctx.fillRect(x*w,y*h,r*1.35,r*1.35)}
}
paint();window.addEventListener('resize',paint);
const globe=$('orb'),ctx=globe.getContext('2d');
globe.width=800;globe.height=1000;
function draw(t){
 ctx.clearRect(0,0,800,1000);
 const g=ctx.createRadialGradient(415,422,126,415,422,425);
 ['#100818','#261021','#903112','#ff7120','#d4511200'].forEach((c,i)=>g.addColorStop([0,.48,.61,.64,1][i],c));
 ctx.fillStyle=g;ctx.fillRect(0,0,800,1000);
 for(let j=-42;j<=42;j++){
  const a=j*.036,r=Math.cos(a),m=Math.round(r*162);
  for(let i=0;i<m;i++){
    const u=i/m*2*Math.PI+t*.00015,z=Math.cos(u)*r;if(z<0)continue;
    const x=Math.sin(u)*r,y=Math.sin(a);
    ctx.fillStyle='rgba(255,178,123,'+(.14+.72*Math.pow(Math.sin(i*.28+j*.13),4))+')';
    ctx.fillRect(415+315*(.927*x+.375*y),422+315*(.927*y-.375*x),3,3)
  }
 }
}
draw(0);let prev=0;
function animate(t){if(t-prev>55&&globe.getBoundingClientRect().top<innerHeight&&globe.getBoundingClientRect().bottom>0){draw(t);prev=t}requestAnimationFrame(animate)}
if(!reduce)requestAnimationFrame(animate);
function scrollNav(){
 document.querySelector('header').classList.toggle('scrolled',scrollY>60);
 const section=['create','settings','library','help'].filter(k=>$(k).getBoundingClientRect().top<160).pop();
 all('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+section))
}
scrollNav();addEventListener('scroll',scrollNav,{passive:true});
let local=false,latest=[],busy=false,currentJob=null,limit=6;
const keys=['request','clips','min-duration','max-duration','quality','vertical','language','engine','subtitles','whisper-model'];
function settings(){
 const brief=$('request').value.toLowerCase(),span=brief.match(/([\d.]+)\s*(?:-|–|—|to)\s*([\d.]+)\s*(m|s)/);
 const count=$('clips').value||brief.match(/(\d+)\s+(?:(?:funny|viral|short|best)\s+)?(?:clips?|shorts?|reels?)/)?.[1]||5;
 const factor=span?.[3]==='m'?60:1, min=$('min-duration').value||Number(span?.[1])*factor||15,max=$('max-duration').value||Number(span?.[2])*factor||60;
 const tall=$('vertical').value?$('vertical').value!=='off':!/(landscape|horizontal|16:9)/.test(brief)&&(max<=60||/shorts?|vertical|9:16/.test(brief));
 const quality=$('quality').value||brief.match(/\d{3,4}p|4k|best quality/)?.[0]||'1080p';
 $('format').innerHTML=icon(local?'film':tall?'phone':'film')+(local?'Original size':tall?'Vertical':'Original');
 $('resolution').hidden=local;$('resolution').textContent=quality==='best'?'Best':quality;
 $('caption').innerHTML=icon('captions')+(local?'Whisper':$('subtitles').value==='off'?'Captions off':'Captions on');
 $('preset').textContent=local?'SUBTITLES':tall?'VERTICAL VIDEO':'ORIGINAL ASPECT';
 $('spec').textContent=local?'Full video':count+(count==1?' clip':' clips');
 $('details').textContent=local?'Highlighted words · Local transcription':min+'–'+max+' sec  ·  '+quality;
 $('filename').textContent=$('file').files[0]?.name||'Choose a video or drop it here';
 $('apply').innerHTML=(local?$('file').files.length:$('url').value.trim())?$('action').textContent+icon('arrow'):'Back to source '+icon('up');
}
function setMode(file){
 local=file;all('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String((b.dataset.mode==='file')===local)));
 ['source','clipSettings','subfield','engfield','fullfield'].forEach(k=>$(k).hidden=local);
 $('local').hidden=!local;$('url').disabled=local;$('file').disabled=!local;$('file').required=local;
 ['clips','min-duration','max-duration'].forEach(k=>$(k).disabled=local);
 $('title').textContent=local?'Style your subtitles.':'Shape your clips.';
 $('action').textContent=local?'Caption video':'Create clips';$('alert').textContent='';settings()
}
all('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode==='file'));
setMode(false);$('project').oninput=settings;$('project').onreset=()=>setTimeout(settings);
$('apply').onclick=()=>{if(local?$('file').files.length:$('url').value.trim())$('project').requestSubmit();else{location.hash='create';(local?$('file'):$('url')).focus({preventScroll:true})}};
const box=document.querySelector('.composer');
box.ondragover=e=>{e.preventDefault();box.classList.add('drag')};box.ondragleave=()=>box.classList.remove('drag');
box.ondrop=e=>{e.preventDefault();box.classList.remove('drag');if(e.dataTransfer.files.length){setMode(true);$('file').files=e.dataTransfer.files;settings()}};
const endpoint=(type,name)=>'/'+type+'/'+encodeURIComponent(name);
function openVideo(name){
 const player=$('player'),v=player.querySelector('video');
 player.querySelector('strong').textContent=name;v.src=endpoint('media',name);player.querySelector('a').href=endpoint('download',name);
 player.showModal();v.play().catch(()=>{})
}
$('close').onclick=()=>$('player').close();$('player').onclose=()=>{const v=$('player').querySelector('video');v.pause();v.removeAttribute('src');v.load()};
function render(){
 $('list').replaceChildren();$('total').textContent=latest.length;
 $('more').hidden=latest.length<=limit;
 if(!latest.length)$('list').textContent='Your exported videos will appear here.';
 latest.slice(0,limit).forEach(({name,size,modified})=>{
 const card=document.createElement('article');card.className='card';
 card.innerHTML='<button class="preview"><img loading="lazy" alt=""><span class="play">'+icon('play')+'</span></button><div class="info"><div><strong></strong><small></small></div><a download>'+icon('download')+'</a></div>';
 const title=name.replace(/\.mp4$/i,'').replace(/[_-]+/g,' ');
 card.querySelector('strong').textContent=title;card.querySelector('strong').title=name;
 card.querySelector('small').textContent=new Date(modified*1000).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'})+'  ·  '+(size/1048576).toFixed(1)+' MB';
 card.querySelector('img').src=endpoint('thumb',name);
 const btn=card.querySelector('button'),a=card.querySelector('a');
 btn.setAttribute('aria-label','Play '+title);btn.onclick=()=>openVideo(name);a.href=endpoint('download',name);a.setAttribute('aria-label','Download '+title);
 $('list').append(card)
 })
}
async function library(){
 try{latest=await (await fetch('/api/library')).json();render()}
 catch{$('list').textContent='Library unavailable. Check that the local studio is running.'}
}
$('more').onclick=()=>{limit+=6;render()};$('refresh').onclick=library;
function showJob(s){
 busy=['running','loading','stopping'].includes(s.state);
 $('go').disabled=$('apply').disabled=busy;
 $('status').hidden=s.state==='idle';$('stage').textContent=s.message||'Preparing video';
 $('status').querySelector('.spinner').hidden=!busy;$('stop').textContent=busy?'Stop':'Dismiss';$('stop').disabled=['loading','stopping'].includes(s.state);
 $('elapsed').textContent=busy?Math.max(0,Math.floor(Date.now()/1000-s.started))+'s elapsed':s.state==='done'?s.files.length+' ready · See My clips':'';
}
async function poll(){
 try{const s=await(await fetch('/api/status')).json();
 if(currentJob||['running','loading','stopping'].includes(s.state)){
 currentJob=s.started;showJob(s);
 if(!busy){currentJob=null;await library();if(s.state==='done')location.hash='library'}
 }}catch{if(busy)showJob({state:'error',message:'Connection lost. Restart the studio and refresh.'})}
}
$('stop').onclick=async()=>{if(!busy){$('status').hidden=true;return}await fetch('/api/stop',{method:'POST',headers:{'X-Clipper':'studio'}});poll()};
$('project').onsubmit=async e=>{
 e.preventDefault();if(busy)return;
 const opts=Object.fromEntries(keys.map(k=>[k,$(k).value]));
 const f=local?$('file').files[0]:null;
 opts.full=$('full').checked;opts.url=$('url').value.trim();if(f)opts.file=f.name;
 if(!f&&!/^https:\/\/(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be)\//i.test(opts.url)){
 $('alert').textContent='Paste a YouTube link beginning with https://';location.hash='create';return
 }
 $('alert').textContent='';showJob({state:'loading',message:'Preparing video',started:Date.now()/1000});
 try{
 const r=await fetch('/api/run',{method:'POST',headers:{'X-Clipper':'studio','X-Options':encodeURIComponent(JSON.stringify(opts))},body:f});
 const data=await r.json();if(!r.ok)throw Error(data.error);
 currentJob=true;await poll()
 }catch(err){showJob({state:'error',message:err.message})}
};
library();poll();setInterval(()=>{if(currentJob)poll()},1500);
