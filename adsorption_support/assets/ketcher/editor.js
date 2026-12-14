"use strict";
const $ = id => document.getElementById(id);
const token = location.pathname.split("/").filter(Boolean)[0];
const frame = $("editor");
const embedded = new URLSearchParams(location.search).has("embedded");
if (embedded) {
  document.body.classList.add("embedded");
  $("apply").innerHTML = "生成三维并使用";
}
let ketcher, ready = false, revision = 0, verified = null, snapshot = null, saving;
let pendingLoad = Promise.resolve(), syncing, sourceEpoch = 0, replacing = false;
let initialState;
let markReady;
const initialized = new Promise(resolve => { markReady = resolve; });
window.aeDirty = false;
const tell = text => { $("activity").textContent = text; };
const error = text => { $("error").textContent = text; if(text) tell(text); };
async function api(action, data) {
  const response = await fetch("api/" + action, {method:"POST", headers:{"Content-Type":"application/json","X-Editor-Session":token}, body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "绘图未能返回，请保留草稿后重试。");
  return result;
}
function changed() {
  revision++; verified = snapshot = null; window.aeDirty = true;
  $("apply").disabled = true; $("review").disabled = !ready;
  $("summary").textContent = "绘图已变动，请重新核对化学身份。";
  for (const id of ["charge","hydrogen","radical","stereo","smiles"]) $(id).textContent = "—";
  clearTimeout(saving); saving = setTimeout(saveDraft, 300);
  api("dirty", {revision, source_epoch:sourceEpoch}).catch(e => error(e.message));
  clearTimeout(syncing);
  if (embedded) syncing = setTimeout(() => window.aeReview(true), 650);
}
async function saveDraft(checkpoint = false) {
  if (!ready) return;
  try {
    const ket = await ketcher.getKet();
    const result = await api("draft", {ket, checkpoint});
    $("save").setAttribute("aria-disabled","false");
    $("checkpoint").textContent = "草稿已保留在本机";
    return result;
  } catch (e) { error("草稿尚未保存。" + e.message); }
}
window.aeFlush = async () => {
  await pendingLoad;
  clearTimeout(saving);
  if (ready && !(await saveDraft())) return;
  await api("flushed", {});
};
async function init() {
  if (ready) return;
  ketcher = frame.contentWindow.ketcher;
  if (!ketcher) return;
  ready = true;
  try {
    const initial = initialState;
    sourceEpoch = initial.source_epoch || 0;
    if (initial.molblock) await ketcher.setMolecule(initial.molblock);
    $("spin").value = initial.spin || "";
    ketcher.editor.subscribe("change", () => {
      if (replacing) return;
      $("spin").value = "";
      changed();
    });
    $("review").disabled = false;
    tell("先选模板，再在已有键上并环。长按工具可展开更多类型。");
    await saveDraft();
    markReady();
  } catch(e) { ready = false; error(e.message); tell("绘图工具未能初始化，请从工作台重开。"); }
}
window.addEventListener("message", event => {
  if (event.source !== frame.contentWindow || event.origin !== location.origin) return;
  if (event.data?.eventType === "init") init();
  if (event.data?.eventType === "ae-language" && ["zh-CN", "en"].includes(event.data.language)) {
    $("language").value = event.data.language;
    api("language", {language:event.data.language}).catch(e => error(e.message));
  }
});
frame.addEventListener("load", init);
window.aeSetLanguage = async code => {
  if (!["zh-CN", "en"].includes(code)) return;
  localStorage.setItem("ketcher-language", code);
  $("language").value = code;
  if (frame.contentWindow.aeKetcherLanguage) await frame.contentWindow.aeKetcherLanguage.change(code);
};
$("language").addEventListener("change", () => window.aeSetLanguage($("language").value));
fetch("api/initial").then(response => response.json()).then(initial => {
  initialState = initial;
  localStorage.setItem("ketcher-language", initial.language);
  $("language").value = initial.language;
  frame.src = "ketcher/index.html?disableMacromoleculesEditor=true&hiddenControls=about,help,miew";
}).catch(e => error("绘图未能载入。" + e.message));
$("spin").addEventListener("input", changed);
window.aeReview = async (automatic = false) => {
  await pendingLoad;
  if (!ready) return;
  clearTimeout(syncing);
  const at = revision, epoch = sourceEpoch;
  $("review").disabled = true; $("apply").disabled = true; error("");
  try {
    tell("正在核对分子图、电荷、氢数和立体化学…");
    const molblock = await ketcher.getMolfile("v3000");
    const ket = await ketcher.getKet();
    const data = {molblock, ket, spin:$("spin").value, revision:at, source_epoch:epoch,
                  automatic:automatic === true};
    if (at !== revision || epoch !== sourceEpoch) return;
    const result = await api("review", data);
    if (at !== revision) { tell("绘图已变动，请重新核对。"); return; }
    snapshot = data; verified = result;
    $("formula").textContent = result.formula;
    $("charge").textContent = result.charge;
    $("hydrogen").textContent = result.hydrogens;
    $("radical").textContent = result.radicals;
    $("stereo").textContent = result.stereochemistry;
    $("smiles").textContent = result.smiles;
    $("summary").textContent = "身份已核对。返回草稿后可检查三维与锚点。";
    $("anchors").textContent = result.anchors.length ? "已核对原子对应，保留原锚点 " + result.anchors.join("、") + "。返回后请复查。" : "本次返回后请在工作台选择实际结合的原子。";
    $("apply").disabled = false;
    tell("核对完成，可以生成三维。多重度未知时保持留空。");
  } catch(e) { tell("请修正绘图后重新核对。"); error(e.message); }
  finally { $("review").disabled = !ready; }
};
$("review").addEventListener("click", () => window.aeReview());
window.aeSetSpin = value => { $("spin").value = value; changed(); };
window.aeHistory = redo => { if (ready) redo ? ketcher.editor.redo() : ketcher.editor.undo(); };
window.aeSetMolecule = payload => {
  pendingLoad = pendingLoad.then(async () => {
    await initialized;
    await saveDraft(true);
    replacing = true;
    clearTimeout(syncing);
    try {
      sourceEpoch = payload.source_epoch;
      await ketcher.setMolecule(payload.molblock || "");
      $("spin").value = payload.spin || "";
      revision++; verified = snapshot = null;
      window.aeDirty = false;
      await saveDraft();
    } finally { replacing = false; }
  });
  return pendingLoad;
};
window.aeLoadKet = value => {
  pendingLoad = pendingLoad.then(async () => {
    await initialized;
    await saveDraft();
    try { await ketcher.setMolecule(value); changed(); }
    catch(e) { error(e.message); }
  });
  return pendingLoad;
};
$("apply").addEventListener("click", async () => {
  if (!verified || !snapshot) return;
  $("apply").disabled = true; $("review").disabled = true; error("");
  try {
    if ((await ketcher.getKet()) !== snapshot.ket) { changed(); tell("绘图已变动，请重新核对。"); return; }
    await api("return", {...snapshot, proof:verified.proof});
    window.aeDirty = false; clearTimeout(saving);
    tell("正在工作台中生成三维。可继续在这里修改分子。");
    $("checkpoint").textContent = "草稿已核对并使用";
    $("review").disabled = false;
  } catch(e) { error(e.message); $("apply").disabled = false; $("review").disabled = false; }
});
window.addEventListener("beforeunload", event => { if(window.aeDirty) { event.preventDefault(); event.returnValue = ""; } });
