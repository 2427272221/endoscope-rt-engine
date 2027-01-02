// Optional local Chromium launcher. The original CDP tests own all interactions and checks.
const { chromium } = require("playwright");

async function main() {
  const [executablePath, ...argv] = process.argv.slice(2);
  const profile = "--user-data-dir=";
  const dir = argv.find(a => a.startsWith(profile)).slice(profile.length);
  const args = argv.filter(a => a.startsWith("--") && !a.startsWith(profile) && !a.startsWith("--headless"));
  args.push("--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-shader-disk-cache");
  const context = await chromium.launchPersistentContext(dir, {
    executablePath, args, headless: true, viewport: null, timeout: 30000,
    ignoreDefaultArgs: ["--disable-features", "--disable-background-timer-throttling"],
  });
  if (!context.pages().length) await context.newPage();
  context.once("close", () => process.stdin.destroy());
  process.stdin.once("end", () => context.close().catch(() => {}));
  process.stdin.resume();
  console.log("ready");
}

main().catch(error => { console.error(error); process.exitCode = 1; });
