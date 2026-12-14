// Run with playwright-cli run-code on the read-only loopback Pendant page.
// Also accepts the viewer page of a local test gateway after password sign-in.
async page => {
  if (!page.url().startsWith("http://127.0.0.1:")) throw Error("Use a loopback read-only fixture");
  const b = await (await page.request.get(new URL("/api/pendant/bootstrap",page.url()).href)).json();
  if (b.read_only !== true) throw Error("Requires read-only Studio");
  const check = (value, label) => { if (!value) throw Error(label); };
  const message = page.locator("#drag-message");
  const path = async action => {
    const response = page.waitForResponse("**/api/pendant/plan",{timeout:6500});
    await action();
    const plan = await (await response).json();
    await page.waitForFunction(() => document.querySelector("#drag-message").textContent !== "Checking path…");
    return plan;
  };
  const reset = async () => {
    await page.reload();
    await page.locator("#height-value").filter({hasText:"mm high"}).waitFor();
    await page.waitForTimeout(300);
  };
  const desktop = {width:1280, height:720};
  await page.setViewportSize(desktop);
  await reset();
  const m = page.mouse;
  await m.move(566,338);
  await m.down();
  const edge = await path(() => m.move(634,350,{steps:10}));
  check(!edge.ok && edge.requested_tcp_xyz_m, "missing boundary or intent");
  const limited = await message.textContent();
  const reverse = await path(() => m.move(624,349));
  await m.up();
  check(reverse.ok && reverse.target.tcp_xyz_m[1]>edge.target.tcp_xyz_m[1], "failed immediate reversal");
  const frames = await page.evaluate(()=>performance.getEntriesByName("pendant-input-frame").map(e=>e.duration));
  const latency = await page.evaluate(()=>performance.getEntriesByName("pendant-ik-preview").map(e=>e.duration));
  await reset();
  await m.move(566,338);
  const raised = await path(() => m.wheel(0,-60));
  check(raised.ok && raised.target.tcp_xyz_m[2]>b.home.tcp_xyz_m[2]+.005,"wheel elevation");
  await page.locator("#move-hold-btn").hover();
  await m.down();
  await page.waitForTimeout(raised.duration_s*1000+450);
  await m.up();
  check((await page.locator("#move-hold-label").textContent()).includes("At target"),"sim hold");
  await reset();
  await page.locator("#precision > summary").click();
  await page.locator("#target-z-input").fill(String(1000*b.home.tcp_xyz_m[2]+220));
  const up = await path(()=>page.locator("#target-solve-btn").click());
  check(!up.ok && up.ik_residual_mm>70,"false pass on impossible Z");
  await reset();
  await m.move(92,380);await m.down();await m.move(150,410,{steps:5});await m.up();
  check(await page.evaluate(()=>!performance.getEntriesByName("pendant-ik-preview").length),"orbit moved arm");
  await page.setViewportSize({width:390,height:844});
  await reset();
  await page.locator('[data-plane="height"]').click();
  await m.move(295,284);await m.down();
  const phone = await path(()=>m.move(295,270,{steps:2}));
  await m.up();
  check(phone.ok && phone.target.tcp_xyz_m[2]>b.home.tcp_xyz_m[2]+.007,"mobile height");
  await page.setViewportSize(desktop);
  const entry = page.url();
  await page.goto(new URL("?start=folded",entry).href);
  await page.locator("#ready-preview").waitFor({state:"visible", timeout:5000});
  const ready = await path(()=>page.locator("#ready-preview").click({timeout:5000}));
  check(ready.ready_pose && ready.ok && ready.trajectory_validated && !ready.execution_authorized, "ready preview");
  await page.goto(entry);
  return {ready:ready.ready_pose,limited, reverse_mm:reverse.ik_residual_mm, input_frame_ms:frames, preview_ms:latency, wheel_mm:raised.ik_residual_mm,
          impossible_mm:up.ik_residual_mm, mobile_mm:phone.ik_residual_mm};
}
