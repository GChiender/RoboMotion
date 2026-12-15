import * as T from 'three'
import {OrbitControls} from '/orbit.js'
import {STLLoader} from '/stl.js'

const GOLD='#ffc14a',TEAL='#6be5c2',BLUE='#65d6f4', V=(...a)=>new T.Vector3(...a)
const v2=(a,z)=>V(a[0],a[1],z)
const TAU=Math.PI*2
export function map(canvas,s,frame,auto,done,scale=1){
  const c=canvas.getContext('2d'),w=canvas.width,h=canvas.height
  const [W,H]=s.size, k=Math.min(w/(W+1.6),h/(H+1.4))*scale
  c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,w,h)
  c.translate((w-k*W)/2,(h+k*H)/2);c.scale(k,-k)
  c.fillStyle='#202d39';c.fillRect(0,0,W,H)
  c.lineWidth=1/k;c.strokeStyle='#394855';c.beginPath()
  for(let i=1;i<W;i++){c.moveTo(i,0);c.lineTo(i,H)}
  for(let i=1;i<H;i++){c.moveTo(0,i);c.lineTo(W,i)}
  c.stroke();c.strokeStyle='#8493a4';c.strokeRect(0,0,W,H)
  for(const [x,y,X,Y] of s.boxes){c.fillStyle='#536375';c.fillRect(x,y,X-x,Y-y)}
  if(frame.solid)for(const [x,y,X,Y] of s.extra){c.fillStyle='#ff7553';c.fillRect(x,y,X-x,Y-y)}
  if(auto){
    c.beginPath();c.lineWidth=2.6/k;c.strokeStyle=GOLD
    for(const p of s.legs.flat())c.lineTo(...p)
    c.setLineDash([9/k,6/k]);c.stroke();c.setLineDash([])
    s.points.forEach(([x,y],i)=>{
      c.save();c.translate(x,y);c.scale(1/k,-1/k);c.beginPath()
      c.fillStyle=done.includes(i+1)?TEAL:GOLD;c.arc(0,0,12,0,TAU);c.fill()
      c.fillStyle='#171d23';c.font='bold 17px monospace';c.textAlign='center';c.fillText(i+1,0,6);c.restore()
    })
  }
  if(!auto&&frame.path?.length){
    c.strokeStyle=GOLD;c.lineWidth=3/k;c.beginPath()
    for(const point of frame.path)c.lineTo(...point)
    c.stroke()
  }
  c.translate(...frame.xyz.slice(0,2));c.rotate(frame.angles[2]*Math.PI/180)
  c.fillStyle=BLUE;c.beginPath();c.arc(0,0,.4,0,TAU);c.fill()
  c.fillStyle='#0c2332';c.beginPath();c.moveTo(.32,0);c.lineTo(-.22,.24);c.lineTo(-.11,0);c.lineTo(-.22,-.24);c.fill()
}
function label(text,color){
  const c=document.createElement('canvas');c.width=128;c.height=128
  const p=c.getContext('2d')
  p.fillStyle='#10171f';p.strokeStyle=color;p.lineWidth=6;p.beginPath();p.arc(64,64,57,0,TAU);p.fill();p.stroke()
  p.font='bold 69px sans-serif';p.textAlign='center';p.fillStyle=color;p.fillText(text,64,88)
  const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace
  const icon=new T.Sprite(new T.SpriteMaterial({map:tex,transparent:true,depthWrite:false}))
  icon.scale.setScalar(.4);return icon
}
function texture(){
  const c=document.createElement('canvas');c.width=c.height=512
  const g=c.getContext('2d')
  g.fillStyle='#435565';g.fillRect(0,0,512,512)
  g.strokeStyle='#526575';g.lineWidth=1
  for(let n=0;n<512;n+=128){g.beginPath();g.moveTo(n,0);g.lineTo(n,512);g.moveTo(0,n);g.lineTo(512,n);g.stroke()}
  g.strokeStyle='#2e404f';g.lineWidth=3;g.strokeRect(0,0,512,512)
  g.fillStyle='#7c91a3'
  for(const a of [0,512])for(const b of [0,512]){g.fillRect(a-12,b-2,24,4);g.fillRect(a-2,b-12,4,24)}
  const tex=new T.CanvasTexture(c);tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=8
  return tex
}
function free(root){
  root.traverse(o=>{
    if(!o.isSprite)o.geometry?.dispose()
    o.material?.map?.dispose()
    o.material?.dispose()
  })
  root.removeFromParent()
}

export async function create(el,meshes){
  const canvas=document.createElement('canvas')
  const context=canvas.getContext('webgl2',{antialias:true,alpha:false})
  if(!context){
    const flat=document.createElement('canvas');flat.width=1200;flat.height=960
    el.append(flat);flat.style.objectFit='contain'
    let scale=1,last
    const draw=()=>{if(last)map(flat,...last,scale)}
    return {flat:true,show(...args){last=args;draw()},zoom(f){scale=Math.max(.5,Math.min(2,scale*f));draw()},view(){scale=1;draw()}}
  }
  T.Object3D.DEFAULT_UP.set(0,0,1)
  const renderer=new T.WebGLRenderer({canvas,context,antialias:true})
  el.append(renderer.domElement)
  renderer.setPixelRatio(Math.min(1.75,window.devicePixelRatio))
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(39,1,.02,75),orbit=new OrbitControls(cam,renderer.domElement)
  scene.background=new T.Color('#172431');scene.fog=new T.FogExp2('#172431',.039)
  const sky=new T.HemisphereLight(0xe6f3ff,0x8a99ad,1.75)
  const sun=new T.DirectionalLight(0xfff4df,2.1),fill=new T.DirectionalLight(0xb3d9ff,1.25)
  sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
  Object.assign(sun.shadow.camera,{left:-8,right:8,top:8,bottom:-8,near:1,far:32})
  sun.shadow.normalBias=.004;sun.shadow.bias=-.00014;fill.position.set(-2,5,6)
  scene.add(sky,sun,sun.target,fill)
  const loader=new STLLoader(),parts=new Map()
  const bot=await Promise.all(Object.entries(meshes).map(async([name,d])=>{
    if(!parts.has(d.path))parts.set(d.path,loader.loadAsync('/'+d.path))
    const geo=await parts.get(d.path)
    const color=name.endsWith('_foot')?'#18212b':name.endsWith('_hip')?'#394854':
        name.endsWith('_calf')?'#66788d':name==='base_link'?'#e9eff2':'#ffad27'
    const part=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.57,metalness:.16}))
    part.scale.fromArray(d.scale);part.castShadow=true;part.receiveShadow=true
    scene.add(part);return part
  }))
  // Centre path and its fitted circle are guides only. Neither goes into the physics scene.
  const pathRoot=new T.Group()
  scene.add(pathRoot)
  const circle=new T.LineLoop(new T.BufferGeometry().setFromPoints(
    Array.from({length:160},(_,i)=>V(Math.cos(i*TAU/160),Math.sin(i*TAU/160),0))),
    new T.LineDashedMaterial({color:BLUE,dashSize:.062,gapSize:.04,transparent:true,opacity:.92}))
  circle.computeLineDistances()
  const trailMat=new T.MeshBasicMaterial({color:GOLD})
  const tile=new T.Mesh(new T.BoxGeometry(1,.022,.002),trailMat)
  const trail=new T.InstancedMesh(tile.geometry,trailMat,100)
  trail.frustumCulled=false
  const arm=new T.Mesh(new T.BoxGeometry(1,.008,.002),new T.MeshBasicMaterial({color:BLUE}))
  const pivot=new T.Mesh(new T.CircleGeometry(.026,22),arm.material)
  pathRoot.add(circle,trail,arm,pivot)
  function showFit(f,auto){
    const pts=f.path||[], curve=f.turn||f.turns?.at(-1)
    pathRoot.visible=!auto&&pts.length>1
    if(!pathRoot.visible)return
    trail.count=pts.length-1
    for(let i=1;i<pts.length;i++){
      const [x,y]=pts[i-1],[X,Y]=pts[i]
      tile.position.set((x+X)/2,(y+Y)/2,.017)
      tile.rotation.z=Math.atan2(Y-y,X-x);tile.scale.x=Math.hypot(X-x,Y-y)+.008
      tile.updateMatrix();trail.setMatrixAt(i-1,tile.matrix)
    }
    trail.instanceMatrix.needsUpdate=true
    circle.visible=pivot.visible=arm.visible=!!curve?.center
    if(!circle.visible)return
    const [x,y]=curve.center,[X,Y]=pts.at(-1)
    circle.position.set(x,y,.012);circle.scale.setScalar(curve.radius)
    pivot.position.set(x,y,.014)
    arm.position.set((x+X)/2,(y+Y)/2,.011)
    arm.rotation.z=Math.atan2(Y-y,X-x);arm.scale.x=Math.hypot(X-x,Y-y)
  }
  const tracker=new T.Group();scene.add(tracker)
  function ring(parent,r,tint,width=.012){
    const o=new T.Mesh(new T.RingGeometry(r,r+width,80),new T.MeshBasicMaterial({color:tint,side:T.DoubleSide}))
    o.position.z=.009;parent.add(o);return o
  }
  ring(tracker,.69,BLUE,.009)
  const tri=new T.Shape();tri.moveTo(.7,-.083);tri.lineTo(.88,0);tri.lineTo(.7,.083)
  const head=new T.Mesh(new T.ShapeGeometry(tri),new T.MeshBasicMaterial({color:BLUE}));head.position.z=.012;tracker.add(head)
  let room,obstacle,pins,site,manual,frame,mode='follow',dirty=true,occluders=[]
  function build(s,auto){
    if(room)free(room)
    room=new T.Group();scene.add(room);obstacle=new T.Group();room.add(obstacle);pins=[];occluders=[]
    const [w,h]=s.size
    sun.target.position.set(w/2,h/2,0);sun.position.set(w/2+4,h/2-5,10)
    const tex=texture();tex.repeat.set(w,h)
    const floor=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshStandardMaterial({map:tex,roughness:.88}))
    floor.position.set(w/2,h/2,0);floor.receiveShadow=true;room.add(floor)
    function box(root,xyz,dims,color,lit=true){
      const geometry=new T.BoxGeometry(...dims)
      const o=new T.Mesh(geometry,lit?new T.MeshStandardMaterial({color,roughness:.8}):new T.MeshBasicMaterial({color}))
      o.position.fromArray(xyz);o.receiveShadow=o.castShadow=lit;root.add(o)
      return o
    }
    for(const sign of [0,1]){
      box(room,[w/2,h*sign,.065],[w,.065,.13],'#7b93a8')
      box(room,[w*sign,h/2,.065],[.065,h,.13],'#7b93a8')
      box(room,[w/2,(h-.28)*sign+.14,.004],[w-.25,.026,.005],'#c1cfdb')
      box(room,[(w-.28)*sign+.14,h/2,.004],[.026,h-.25,.005],'#c1cfdb')
    }
    for(const [x,y,X,Y,height] of s.boxes){
      const a=(x+X)/2,b=(y+Y)/2,l=X-x,r=Y-y
      const shelf=new T.Group();room.add(shelf)
      box(shelf,[a,b,(height-.04)/2],[l,r,height-.04],'#536678')
      box(shelf,[a,b,height-.04],[l+.008,r+.008,.08],'#8395a5')
      box(shelf,[a,b,.08],[l+.01,r+.01,.16],'#2c3d4c')
      for(let z=.38;z<height-.1;z+=.4)box(shelf,[a,b,z],[l+.01,r+.01,.018],'#354958')
      for(const i of [x,X])for(const j of [y,Y]){
        box(shelf,[i,j,height*.5],[.035,.035,height],'#2c3d4e')
        box(shelf,[i,j,.26],[.045,.045,.12],GOLD,false)
        if(height>.7)box(shelf,[i,j,height-.19],[.045,.045,.1],GOLD,false)
      }
      occluders.push([shelf,new T.Box3(V(x,y,0),V(X,Y,height))])
    }
    for(const [x,y,X,Y,z] of s.extra){
      box(obstacle,[(x+X)/2,(y+Y)/2,z/2],[X-x,Y-y,z],'#ff582b',false)
      ring(obstacle,.32,'#ff8e66',.024).position.set((x+X)/2,(y+Y)/2,.015)
    }
    if(auto){
      for(const leg of s.legs) for(let i=1;i<leg.length;i++){
        const a=v2(leg[i-1],.006),b=v2(leg[i],.006),d=b.clone().sub(a)
        const dashed=new T.Group();room.add(dashed);dashed.position.copy(a)
        dashed.rotation.z=Math.atan2(d.y,d.x)
        const len=d.length(),n=Math.ceil(len/.25)
        for(let j=0;j<n;j++)box(dashed,[(j+.5)*len/n,0,0],[len/n*.65,.032,.003],GOLD,false)
      }
      s.points.forEach(([x,y],i)=>{
        const anchor=new T.Group();anchor.position.set(x,y,0);room.add(anchor)
        const base=ring(anchor,.26,GOLD,.024)
        box(anchor,[0,0,.29],[.012,.012,.58],GOLD,false)
        const icon=label(String(i+1),GOLD);icon.position.z=.7;icon.renderOrder=2;icon.material.depthTest=false;anchor.add(icon)
        pins.push([icon,base])
      })
    }
  }
  orbit.minDistance=.85;orbit.maxDistance=35;orbit.maxPolarAngle=1.48
  orbit.addEventListener('change',()=>dirty=true)
  function resize(){
    const {clientWidth:w,clientHeight:h}=el
    cam.aspect=w/h;cam.updateProjectionMatrix();renderer.setSize(w,h,false)
    if(mode!=='follow')view(mode)
    dirty=true
  }
  function view(k){
    mode=k
    if(!frame)return
    const [w,h]=site.size
    const d=Math.max(w/Math.min(1.7,cam.aspect),h)*1.62
    orbit.enablePan=mode!=='follow';orbit.enableRotate=mode!=='top'
    if(mode==='follow'){
      orbit.target.set(frame.xyz[0],frame.xyz[1],.34)
      cam.position.copy(orbit.target).add(V(1.1,-1.95,1.13).multiplyScalar(cam.aspect<1.1?1.2:1))
    }else{
      orbit.target.set(w/2,h/2,0)
      cam.position.copy(orbit.target).add(mode==='top'?V(0,-.001,d):V(d*.39,-d*.59,d*1.02))
    }
    orbit.update();dirty=true
  }
  function render(){
    requestAnimationFrame(render)
    if(!dirty||!frame)return
    dirty=false
    pins.forEach(([icon])=>{
      icon.material.depthTest=mode==='follow'
      icon.scale.setScalar(mode==='follow'?.39:.56)
    })
    const toBot=v2(frame.xyz,.32).sub(cam.position)
    const length=toBot.length(),ray=new T.Ray(cam.position,toBot.normalize())
    for(const [shelf,box] of occluders){
      const hit=ray.intersectBox(box,V())
      const hide=mode==='follow'&&((hit&&hit.distanceTo(cam.position)<length)||box.containsPoint(cam.position))
      shelf.visible=!hide
    }
    renderer.render(scene,cam)
  }
  new ResizeObserver(resize).observe(el);resize();render()
  return {
    view,zoom(f){cam.position.sub(orbit.target).multiplyScalar(1/f).add(orbit.target);orbit.update();dirty=true},
    show(s,f,auto,done){
      const reset=site!==s||manual===auto
      frame=f;site=s;manual=!auto
      if(reset){build(s,auto);view(mode)}
      showFit(f,auto)
      obstacle.visible=f.solid
      pins.forEach(([icon,base],i)=>{
        base.material.color.set(done.includes(i+1)?TEAL:GOLD)
        icon.scale.setScalar(mode==='follow'?.39:.56)
      })
      tracker.position.set(f.xyz[0],f.xyz[1],0);tracker.rotation.z=f.angles[2]*Math.PI/180
      if(mode==='follow'){
        const p=v2(f.xyz,.34);cam.position.add(p.clone().sub(orbit.target));orbit.target.copy(p);orbit.update()
      }
      f.body.forEach(([x,y,z,w,a,b,c],i)=>{
        bot[i].position.set(x,y,z);bot[i].quaternion.set(a,b,c,w)
      })
      dirty=true
    }
  }
}
