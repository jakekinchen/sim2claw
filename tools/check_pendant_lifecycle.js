// Playwright CLI run-code. All live routes are intercepted inside this test page.
async page => {
  if (!/^http:\/\/127\.0\.0\.1:\d+\/pendant\.html$/.test(page.url())) throw Error("Loopback preview required");
  const preview = page.url();
  const boot = await (await page.request.get(new URL("/api/pendant/bootstrap", page.url()).href)).json();
  if (boot.read_only !== true) throw Error("Read-only preview required");
  const events = [];
  const live = {session_id:"viewer-fixture", arm:{fresh:true, connected:true,
    follower_degrees:boot.home.physical_units, sample_age_seconds:0.01}, cameras:{cameras:[]}};
  let number = 0;
  const route = async r => {
    const url = new URL(r.request().url()).pathname;
    const reply = json => r.fulfill({json});
    if (url.startsWith("/api/live/cameras/")) return r.fulfill({contentType:"image/svg+xml",body:'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200"><text x="20" y="80" fill="white">Offline test image</text></svg>'});
    if (url === "/api/live/session") return reply({live});
    if (url.startsWith("/api/live/")) return reply(live);
    if (url.endsWith("/status")) return reply({ok:true, enabled:true, hardware_reviewed:true,state:"idle"});
    const body = r.request().postDataJSON();
    const response = state => reply({ok:true,execute:{session_id:"session-"+number, mode:"drag",state,
      ready_token:state==="arming" ? null : "post-arm", measured_degrees:live.arm.follower_degrees,
      target_degrees:live.arm.follower_degrees,drag_target_tcp_mm:body.target_tcp_xyz_m?.map(x=>x*1000)}});
    if (url.endsWith("/drag/start")) {
      number++;
      events.push("start"+number);
      if (number===1) await page.waitForTimeout(260);
      return response("arming");
    }
    if (url.endsWith("/release")) {
      events.push("release"+number);
      return response("stopped");
    }
    if (url.endsWith("/drag/update")) {
      events.push((body.target_tcp_xyz_m?"target":"tick")+number);
      return response("dragging");
    }
    return r.abort();
  };
  const pattern = /\/api\/(live\/|pendant\/execute\/)/;
  await page.route(pattern,route);
  try {
    await page.setViewportSize({width:1280,height:720});
    await page.reload();
    await page.locator("#height-value").filter({hasText:"mm high"}).waitFor();
    await page.locator('[data-exec-mode="live"]').click();
    await page.locator("#live-exec-connect-mirror").click({timeout:3500});
    await page.locator("#live-exec-open-cameras").click({timeout:3500});
    for (const id of ["workcell-clear","cutoff-ready","live-drag-arm"])
      await page.locator("#chk-"+id).check({timeout:4000});
    await page.waitForTimeout(400);
    const m = page.mouse;
    await m.move(829,338);await m.down();await m.move(833,338);await m.up();
    await page.waitForTimeout(550);
    if (events.join(",")!=="start1,release1") throw Error("delayed start "+events);
    await page.locator("#chk-live-drag-arm").check({timeout:3000});
    await m.move(829,338);await m.down();
    await page.waitForTimeout(350);
    await m.move(819,332);
    await page.waitForTimeout(240);
    await page.evaluate(()=>window.dispatchEvent(new Event("blur")));
    await m.up();
    await page.waitForTimeout(250);
    if (events.filter(x=>x==="target2").length<2 || events.at(-1)!=="release2") throw Error("held gesture "+events);
    return events;
  } finally {
    await page.goto("about:blank");
    await page.unroute(pattern,route);
    await page.goto(preview);
  }
}
