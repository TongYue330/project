"use strict";

const byId = (id) => document.getElementById(id);

async function requestTask(url, data) {
    const image = data instanceof File;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), image ? 45000 : 12000);
    let response, result;
    try {
        response = await fetch(url, {
            signal: controller.signal,
            ...(data === undefined ? {} : {
                method: "POST",
                headers: { "Content-Type": image ? data.type : "application/json" },
                body: image ? data : JSON.stringify(data),
            }),
        });
        result = await response.json();
    } catch (error) {
        if (error.name === "AbortError") throw new Error(image ? "识图超时，请重试或手动输入。" : "连接超时，请刷新核对任务状态后再重试。");
        if (error instanceof SyntaxError) throw new Error("服务未返回任务状态，请检查本机服务并刷新。");
        throw error;
    } finally {
        clearTimeout(timeout);
    }
    if (!response.ok) {
        const error = new Error(result.message || "操作失败，请稍后重试。");
        error.status = response.status;
        throw error;
    }
    return result;
}

function showError(error) {
    byId("task-error").textContent = error instanceof TypeError
        ? "连接中断。请稍后重试或刷新页面核对状态。"
        : error.message;
}

function readSession(key) {
    try { return JSON.parse(sessionStorage.getItem(key)); } catch (_) { return null; }
}

function writeSession(key, value) {
    try {
        if (value === null) sessionStorage.removeItem(key);
        else sessionStorage.setItem(key, JSON.stringify(value));
    } catch (_) { /* the workflow also runs without local browser storage */ }
}

let previousRequest;
async function openNewTask(api, input, mode, parentId = null) {
    const question = input.value.trim();
    if (!question) {
        input.focus();
        throw new Error("请输入题目文字。");
    }
    if (Array.from(question).length > input.maxLength) {
        input.focus();
        throw new Error("题目和补充说明合计不能超过 " + input.maxLength + " 字符，请精简后提交。");
    }
    const storageKey = "course-answer-submit:" + (parentId ?? "new");
    const signature = JSON.stringify([question, mode, parentId]);
    const previous = previousRequest?.signature === signature ? previousRequest : readSession(storageKey);
    previousRequest = previous?.signature === signature
        ? previous : { signature, key: crypto.randomUUID().replaceAll("-", "") };
    writeSession(storageKey, previousRequest);
    const task = await requestTask(api, {
        question, mode, request_key: previousRequest.key, parent_id: parentId,
    });
    writeSession(storageKey, null);
    location.assign(task.url);
}

function bindImage(form) {
    const area = byId("image-area"), input = byId("question-image");
    const preview = byId("preview"), info = byId("image-info"), question = byId("question");
    const pick = byId("pick-image"), remove = byId("remove-image"), recognize = byId("recognize");
    let file, url, busy = false, recognized = false;

    function message(text, error = false) {
        info.className = error ? "error" : "hint";
        info.textContent = text;
    }
    function controls() {
        pick.disabled = remove.disabled = input.disabled = busy;
        recognize.disabled = busy || recognized;
        question.readOnly = busy;
        for (const button of form.querySelectorAll("button")) {
            button.disabled = busy || Boolean(file && !recognized);
        }
    }
    function select(next) {
        if (busy) return;
        if (url) URL.revokeObjectURL(url);
        preview.removeAttribute("src");
        byId("image-preview").hidden = true;
        input.value = "";
        file = url = null;
        recognized = false;
        message("");
        if (next && !["image/jpeg", "image/png", "image/webp"].includes(next.type)) {
            message("请选择 JPG、PNG 或 WebP 图片。", true);
        } else if (next && next.size > 8 * 1024 * 1024) {
            message("图片不能超过 8 MB，请裁剪或压缩后再上传。", true);
        } else if (next) {
            file = next;
            url = URL.createObjectURL(file);
            preview.src = url;
            byId("image-preview").hidden = false;
            message("识别结果将添加到题目文字前，请先清除不相关的旧题目。");
        }
        controls();
    }
    pick.onclick = () => input.click();
    remove.onclick = () => select(null);
    input.onchange = () => { if (input.files.length) select(input.files[0]); };
    document.addEventListener("paste", event => {
        const pasted = Array.from(event.clipboardData.files).find(item => item.type.startsWith("image/"));
        if (pasted) { event.preventDefault(); select(pasted); }
    });
    area.ondragover = event => { event.preventDefault(); area.classList.add("dragging"); };
    area.ondragleave = () => area.classList.remove("dragging");
    area.ondrop = event => {
        event.preventDefault();
        area.classList.remove("dragging");
        if (event.dataTransfer.files.length) select(event.dataTransfer.files[0]);
    };
    recognize.onclick = async () => {
        if (!file || busy || recognized) return;
        busy = true;
        controls();
        message("千问正在识别题干、公式和图中条件，请稍候…");
        try {
            const result = await requestTask(area.dataset.api, file);
            const text = [result.question, question.value.trim()].filter(Boolean).join("\n");
            question.value = text;
            recognized = true;
            const usage = result.total_tokens == null ? "" : " · " + result.total_tokens + " Token";
            const hint = result.uncertain ? "有内容看不清，请修正后再生成。" : "请核对题目文字，再点击「生成 AI 解答」。";
            message("识别完成 · " + result.model + " · " + (result.elapsed_ms / 1000).toFixed(2) + " 秒" + usage + "。 " + hint, result.uncertain);
        } catch (error) {
            message(error instanceof TypeError ? "连接中断，请重新识别或手动输入。" : error.message, true);
        } finally {
            busy = false;
            controls();
            if (recognized) question.focus();
        }
    };
    window.addEventListener("pageshow", controls);
    return () => recognized;
}

function bindUpload(form) {
    let busy = false;
    const buttons = Array.from(document.querySelectorAll("#start-task button, #image-area button"));
    window.addEventListener("pageshow", () => {
        busy = false;
        previousRequest = null;
        buttons.forEach((button) => { button.disabled = false; });
    });
    const hasImage = bindImage(form);
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (busy) return;
        busy = true;
        buttons.forEach((button) => { button.disabled = true; });
        byId("task-error").textContent = "";
        try {
            const mode = event.submitter?.value === "manual" ? "manual" : hasImage() ? "image" : "ai";
            await openNewTask(form.dataset.api, byId("question"), mode);
        } catch (error) {
            showError(error);
            busy = false;
            buttons.forEach((button) => { button.disabled = false; });
        }
    });
}

function bindTask(root) {
    const api = root.dataset.api;
    const answer = byId("answer");
    const steps = byId("steps");
    const revision = byId("revision");
    const evidence = byId("evidence");
    const buttons = Array.from(root.querySelectorAll("button"));
    const active = new Set(["waiting", "processing"]);
    const retryable = new Set(["review", "needs_clarification", "insufficient_evidence",
        "out_of_scope", "failed", "cancelled"]);
    let task = JSON.parse(byId("initial-task").textContent);
    const draftKey = "course-answer-draft:" + task.id;
    let lastStatus;
    let timer;
    let busy = false;
    let revisionCounter = 0;
    const started = Date.now();

    function render(next) {
        task = next;
        const status = task.status;
        const reviewable = status === "review" || status === "manual";
        const reading = active.has(status);
        byId("task-label").textContent = task.label;
        const m = task.metrics;
        const local = m?.model === "local-arithmetic";
        const details = [];
        if (local) details.push("本地精确计算 · 未调用模型");
        const basis = {notes: "本地知识库", general: "模型通用知识", mixed: "本地知识库 + 模型通用知识"};
        if (basis[m?.basis]) details.push(basis[m.basis]);
        if (reading) details.push("本页已等待 " + Math.floor((Date.now() - started) / 1000) + " 秒");
        if (m && m.calls) {
            details.push(m.model, (m.elapsed_ms / 1000).toFixed(2) + " 秒", m.calls + " 次调用");
            if (m.total_tokens != null) details.push(m.total_tokens + " Token");
        }
        byId("metrics").textContent = details.join(" · ");
        byId("task-state").classList.toggle("pending", reading);
        byId("task-message").textContent = task.message || (reading
            ? "正在等待处理结果。你可以刷新此页，也可以取消任务。"
            : reviewable || status === "saved" ? "" : task.answer);
        byId("review-form").hidden = !reviewable;
        byId("retry-form").hidden = !retryable.has(status);
        byId("cancel-task").hidden = !(reading || reviewable || (retryable.has(status) && status !== "cancelled"));
        const record = byId("saved-record");
        record.hidden = !task.record_url;
        if (task.record_url) record.href = task.record_url;
        if (status === lastStatus) return;
        lastStatus = status;
        if (retryable.has(status)) revision.value = task.question;
        if (reviewable) {
            const saved = readSession(draftKey);
            answer.value = saved?.answer ?? task.answer;
            steps.value = saved?.steps ?? task.steps.join("\n");
            byId("review-warning").textContent = local
                ? "请核对算式和计算结果，确认后再保存。"
                : status === "manual"
                ? "请填写你或同学核对过的解答。保存后会标注为人工解答。"
                : m?.basis === "general"
                ? "本题由模型根据通用知识解答，没有引用本地笔记。请核对推导与结论后再保存。"
                : m?.basis === "mixed"
                ? "本地笔记只支持部分内容。请分别核对原文引用和模型补充的知识。"
                : "请核对解答和引用。你可以编辑正文和步骤，确认后再保存。";
            evidence.replaceChildren(...task.evidence.map((cite) => {
                const item = document.createElement("li");
                item.textContent = "[" + cite.source_id + "] " + cite.quote;
                return item;
            }));
            byId("evidence-heading").hidden = evidence.hidden = !task.evidence.length;
        }
        if (status === "saved" || status === "cancelled") {
            writeSession(draftKey, null);
        }
    }

    function rememberDraft() {
        writeSession(draftKey, { answer: answer.value, steps: steps.value });
    }

    function schedule(delay = 500) {
        clearTimeout(timer);
        if (active.has(task.status) && !busy) timer = setTimeout(poll, delay);
    }

    async function poll() {
        const generation = revisionCounter;
        let delay = 500;
        try {
            const next = await requestTask(api);
            if (generation !== revisionCounter) return;
            byId("task-error").textContent = "";
            render(next);
        } catch (error) {
            if (generation !== revisionCounter) return;
            showError(error);
            if (error.status === 404 || error.status === 403) return;
            delay = 1800;
        }
        schedule(delay);
    }

    async function act(operation) {
        if (busy) return;
        busy = true;
        revisionCounter += 1;
        clearTimeout(timer);
        byId("task-error").textContent = "";
        buttons.forEach((button) => { button.disabled = true; });
        try {
            const next = await operation();
            if (next) render(next);
        } catch (error) {
            showError(error);
        } finally {
            busy = false;
            buttons.forEach((button) => { button.disabled = false; });
            schedule();
        }
    }

    for (const field of [answer, steps]) field.addEventListener("input", rememberDraft);
    byId("cancel-task").addEventListener("click", () => act(() => requestTask(api + "/cancel", {})));
    byId("save-task").addEventListener("click", () => act(() => requestTask(api + "/save", {
        answer: answer.value, steps: steps.value,
    })));
    byId("retry-task").addEventListener("click", () => act(() => openNewTask(
        root.dataset.create, revision, task.from_image ? "image" : "ai", task.id,
    )));
    byId("manual-task").addEventListener("click", () => act(() => openNewTask(
        root.dataset.create, revision, "manual", task.id,
    )));
    window.addEventListener("pageshow", event => {
        if (event.persisted) location.reload();
    });
    render(task);
    schedule();
}

const upload = byId("start-task");
if (upload) bindUpload(upload);
const review = byId("answer-task");
if (review) bindTask(review);
