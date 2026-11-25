"use strict";

const byId = (id) => document.getElementById(id);

async function requestTask(url, data) {
    const response = await fetch(url, data === undefined ? {} : {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
    });
    const result = await response.json();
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

function bindUpload(form) {
    let busy = false;
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (busy) return;
        busy = true;
        const buttons = Array.from(form.querySelectorAll("button"));
        buttons.forEach((button) => { button.disabled = true; });
        byId("task-error").textContent = "";
        try {
            await openNewTask(form.dataset.api, byId("question"), event.submitter?.value || "ai");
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

    function render(next) {
        task = next;
        const status = task.status;
        const reviewable = status === "review" || status === "manual";
        const reading = active.has(status);
        byId("task-label").textContent = task.label;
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
            byId("review-warning").textContent = status === "manual"
                ? "请填写你或同学核对过的解答。保存后会标注为人工解答。"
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
        root.dataset.create, revision, "ai", task.id,
    )));
    byId("manual-task").addEventListener("click", () => act(() => openNewTask(
        root.dataset.create, revision, "manual", task.id,
    )));
    render(task);
    schedule();
}

const upload = byId("start-task");
if (upload) bindUpload(upload);
const review = byId("answer-task");
if (review) bindTask(review);
