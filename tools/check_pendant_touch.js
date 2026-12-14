// Playwright CLI run-code against local read-only Studio in Chromium.
async page => {
  const preview = page.url();
  if (!/^http:\/\/127\.0\.0\.1:\d+\/pendant\.html$/.test(preview)) throw Error("Expected loopback preview");
  const boot = await (await page.request.get(new URL("/api/pendant/bootstrap",preview).href)).json();
  if (!boot.read_only) throw Error("Read-only preview required");
  const phone = await page.context().browser().newPage({viewport:{width:390,height:844}, hasTouch:true,isMobile:true});
  try {
    await phone.goto(preview);
    const height = phone.locator("#height-value");
    await height.filter({hasText:"mm high"}).waitFor();
    await phone.locator('[data-plane="height"]').tap();
    const cdp = await phone.context().newCDPSession(phone);
    const touch = (type,y) => cdp.send("Input.dispatchTouchEvent",
      {type,touchPoints:y ? [{x:295,y, id:1}] : []});
    const before = await height.textContent();
    const plan = phone.waitForResponse("**/api/pendant/plan",{timeout:4000});
    await touch("touchStart",284);
    await touch("touchMove",268);
    await touch("touchEnd");
    const result = await (await plan).json();
    await phone.waitForTimeout(250);
    const after = await height.textContent();
    if (!result.ok || parseInt(after)-parseInt(before)<8) throw Error("Height mismatch "+before+" / "+after);
    await touch("touchStart",269);
    await touch("touchCancel");
    await phone.waitForTimeout(250);
    if (after!==await height.textContent()) throw Error("Cancelled touch moved the target");
    return {before, after, cancelled:true};
  } finally {
    await phone.close();
  }
}
