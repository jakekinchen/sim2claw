// Run in a read-only Studio page with playwright-cli run-code. Never switch to live mode.
async page => {
  const origin = new URL(page.url());
  if (origin.hostname !== "127.0.0.1" || origin.protocol !== "http:") throw Error("Use local Studio");
  const boot = await (await page.request.get(origin.origin+"/api/pendant/bootstrap")).json();
  if (boot.read_only !== true) throw Error("Read-only fixture required");
  const home = boot.home.tcp_xyz_m.map(n=>n*1000);
  const d = Math.sqrt(32);
  const cases = [["x",8,0,0],["diagonal",-d,d,0],["lift",0,0,8],["fine",2,0,0],["outside",0,0,220]];
  const rows = [];
  await page.setViewportSize({width:1440,height:930});
  const loc = s=>page.locator(s);
  const tcp = async ()=>Promise.all(["x","y","z"].map(async a=>parseFloat(await loc("#tcp-"+a+"-val").textContent())));
  for (const [name,...delta] of cases) {
    await page.reload();
    await loc("#height-value").filter({hasText:"mm high"}).waitFor({timeout:5000});
    if (await loc('[data-exec-mode="sim"]').getAttribute("aria-selected")!=="true") throw Error("Simulation tab required");
    for(let i=0;i<4 && await loc("#dock-speed-text").textContent()!=="50%";i++)
      await loc("#dock-speed-btn").click();
    await page.waitForTimeout(350);
    await loc("#precision > summary").click();
    const start = await tcp();
    const target = home.map((v,i)=>Number((v+delta[i]).toFixed(3)));
    for(const [i,a] of ["x","y","z"].entries())
      await loc("#target-"+a+"-input").fill(String(target[i]));
    const pending = page.waitForResponse(r=>r.url().endsWith("/api/pendant/plan"),{timeout:6500});
    await loc("#target-solve-btn").click();
    const res = await pending;
    const request = res.request().postDataJSON();
    const plan = await res.json();
    if (request.speed_percent!==50 || !target.every((v,i)=>Math.abs(request.target_tcp_xyz_m[i]*1000-v)<1e-6)
        || plan.execution_authorized!==false) throw Error("Intent mismatch "+JSON.stringify(request));
    await page.waitForTimeout(250);
    const btn = loc("#move-hold-btn");
    const disabled = await btn.isDisabled();
    if (name==="outside" ? (plan.ok || !disabled) : (!plan.ok || disabled)) throw Error("Admission "+name+" "+plan.reason);
    if (plan.ok) {
      await btn.hover();
      await page.mouse.down();
      try {
        await loc("#move-hold-label").filter({hasText:"At target"}).waitFor({timeout:7000});
      } finally {await page.mouse.up();}
    }
    const end = await tcp();
    const goal = plan.ok ? plan.target.tcp_xyz_m.map(v=>v*1000) : start;
    if (!end.every((v,i)=>Number.isFinite(v) && Math.abs(v-goal[i])<=0.1))
      throw Error("Displayed pose did not finish at planned pose: "+JSON.stringify({name,goal,end}));
    await page.screenshot({path:"point-"+name+".png"});
    const {start_joints_rad,target:solved,requested_tcp_xyz_m,plan_sha256,motion_sha256,trajectory_validated,
      ok,ik_residual_mm,reason,duration_s,execution_authorized}=plan;
    rows.push({name,start,target,end,disabled,request,plan:{start_joints_rad,target:{joints_rad:solved.joints_rad,
      tcp_xyz_m:solved.tcp_xyz_m},requested_tcp_xyz_m,plan_sha256,motion_sha256,trajectory_validated,ok,
      ik_residual_mm,reason,duration_s,execution_authorized}});
  }
  return {read_only:true,proof_class:"simulation_browser_preview",home,rows};
}
