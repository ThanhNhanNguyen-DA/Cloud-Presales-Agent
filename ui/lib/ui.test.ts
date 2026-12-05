import assert from "node:assert/strict";
import { test } from "node:test";
import { entriesForEvent, gradingStatus, newLogContext, routeBadge } from "./activityLog.ts";
import { apiKey, isAllowed } from "./backend.ts";
import { toUIChunks } from "./chatStream.ts";
import { leadPayload, parseTime } from "./lead.ts";
import { remarkBr } from "./markdown.ts";
import { finalOf, textOf } from "./messages.ts";
import { readEvents } from "./sse.ts";
import type { ChatMessage, StreamEvent } from "./types.ts";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

const texts = (event: StreamEvent, ctx = newLogContext()) => entriesForEvent(event, 1, ctx).map((e) => e.text);
const progress = (node: string, detail = {}): StreamEvent => ({ type: "progress", node, detail });

test("log lines are plain Vietnamese and name tools for humans", () => {
  assert.deepEqual(texts(progress("supervisor", { route: "calculator" })), ["Đã hiểu yêu cầu: Tính toán chi phí / cấu hình"]);
  assert.equal(texts(progress("supervisor", { route: "document", used_corrections: true })).length, 2);
  assert.deepEqual(texts(progress("document", { tools: ["search_cloud_documents", "size_web_app_vm"], found_data: false })),
    ["Đã dùng: kho tài liệu sản phẩm, công cụ ước tính cấu hình máy chủ", "Không tìm thấy dữ liệu phù hợp trong hệ thống"]);
  assert.match(texts(progress("cache", { hit: true }))[0], /đã được trả lời trước đó/);
  assert.match(texts(progress("calculator", { tools: [] }))[0], /hỏi lại/);
  assert.deepEqual(texts({ type: "final", total: 9.55 }), ["Hoàn tất sau 9,6 giây"]);
  assert.deepEqual(texts({ type: "ragas", faithfulness: 0.9, answer_relevancy: 0.756 }),
    ["Chấm điểm chất lượng: bám sát dữ liệu 90%, đúng trọng tâm 76%"]);
  assert.equal(routeBadge("competitor"), "Không xác định");
});

test("a tool is announced once; small talk gets no score; an outage is an error", () => {
  const ctx = newLogContext();
  assert.equal(texts(progress("tool_call", { tool: "size_web_app_vm" }), ctx).length, 1);
  assert.deepEqual(texts(progress("calculator", { tools: ["size_web_app_vm"], found_data: true }), ctx), []);
  texts(progress("supervisor", { route: "general" }), ctx);
  assert.deepEqual(texts({ type: "ragas", answer_relevancy: 0.4 }, ctx), []);
  const out = entriesForEvent(progress("document", { tools: ["x"], found_data: false, tool_failed: true }), 1);
  assert.equal(out.length, 2);
  assert.equal(out[1].level, "error");
});

test("a rewritten draft leaves no trace in the log", () => {
  assert.deepEqual(texts(progress("grader", { verdict: "retry" })), []);
  assert.deepEqual(texts({ type: "reset" }), []);
});

test("grading badge", () => {
  for (const [verdicts, label] of [[["pass"], "Verified"], [["retry", "pass"], "Verified"],
    [["retry", "warn"], "Warning"], [["unverified"], "Warning"], [["skipped"], undefined], [[], undefined]] as const) {
    assert.equal(gradingStatus([...verdicts])?.label, label);
  }
  assert.equal(gradingStatus(["pass"], false)?.label, "Không có dữ liệu");
  assert.equal(gradingStatus(["pass"], false, true)?.label, "Lỗi hệ thống tra cứu");
});

test("SSE survives lines and Vietnamese characters split across chunks", async () => {
  const bytes = new TextEncoder().encode('data: {"type":"token","text":"Mất khoảng"}\n\ndata: {"type":"reset"}');
  const body = new ReadableStream<Uint8Array>({
    start(c) { for (const b of bytes) c.enqueue(Uint8Array.of(b)); c.close(); },
  });
  const events = [];
  for await (const e of readEvents(body)) events.push(e);
  assert.deepEqual(events, [{ type: "token", text: "Mất khoảng" }, { type: "reset" }]);
});

async function chunks(...events: StreamEvent[]) {
  const out = [];
  for await (const c of toUIChunks((async function* () { yield* events; })())) out.push(c);
  return out;
}

test("stream: a reset starts a new draft and final carries the facts", async () => {
  const source = { service: "RDS", category: "Feature", source: "a.pdf", section: null };
  const out = await chunks({ type: "token", text: "sai" }, progress("grader", { verdict: "retry" }), { type: "reset" },
    { type: "token", text: "đúng" }, progress("grader", { verdict: "pass" }),
    { type: "final", response: "đúng", route: "document", sources: [source] });
  assert.deepEqual(out.filter((c) => c.type === "text-start").map((c) => c.id), ["draft-1", "draft-2"]);
  assert.equal(out.filter((c) => c.type === "text-end").length, 2);
  const final = out.find((c) => c.type === "data-final")!.data;
  assert.deepEqual([final.grading, final.sources, final.response], [["retry", "pass"], [source], "đúng"]);
  assert.equal(out.at(-1)!.type, "finish");
});

test("stream: a whole answer is typed out without losing a character", async () => {
  const answer = "  **RDS**\n\n| A | B |\n";
  const deltas = (await chunks({ type: "token", text: answer }, { type: "final", response: answer }))
    .flatMap((c) => (c.type === "text-delta" ? [c.delta] : []));
  assert.ok(deltas.length > 1);
  assert.equal(deltas.join(""), answer);
});

test("stream: a backend error or a cut stream is reported", async () => {
  for (const events of [[{ type: "error" }], [{ type: "token", text: "dở" }]]) {
    const out = await chunks(...events);
    assert.ok(out.some((c) => c.type === "error"));
    assert.ok(!out.some((c) => c.type === "data-final"));
  }
});

test("the page shows the final text, else the latest draft", () => {
  const message: ChatMessage = { id: "1", role: "assistant", parts: [{ type: "text", text: "cũ" }, { type: "text", text: "mới" }] };
  assert.equal(textOf(message), "mới");
  message.parts.push({ type: "data-final", data: { response: "cuối", sources: [], grading: [] } });
  assert.equal(textOf(message), "cuối");
  assert.ok(finalOf(message));
});

test("markdown: <br> works in tables, every other tag stays text", () => {
  const html = (md: string) => renderToStaticMarkup(createElement(Markdown, { remarkPlugins: [remarkGfm, remarkBr], children: md }));
  for (const br of ["<br>", "<br/>", "<BR />"]) {
    assert.match(html(`| A | B |\n| --- | --- |\n| x | **y**${br}z |`), /<strong>y<\/strong><br\/>\s*z<\/td>/);
  }
  const unsafe = html('<style>b{}</style><br><img src=x onerror="alert(1)">\n\n[x](javascript:alert(1))');
  assert.doesNotMatch(unsafe, /<img|<style|javascript:/);
  assert.match(unsafe, /&lt;img/);
  assert.match(html("`<br>`"), /<code>&lt;br&gt;<\/code>/);
});

test("lead payload and time", () => {
  const values = { name: " An ", email: "", phone: "0912345678", day: "2026-12-01", at: "14:00", ccu: "0", app_type: "java" };
  assert.deepEqual(leadPayload("contact", values, "s1"),
    { kind: "contact", session_id: "s1", name: "An", phone: "0912345678", preferred_time: "2026-12-01T14:00:00" });
  assert.deepEqual(leadPayload("config", { ...values, ccu: "500" }, "s1").requirements, { ccu: 500, app_type: "java" });
  assert.deepEqual(parseTime("2026-12-01 9:30"), { day: "2026-12-01", at: "09:30" });
  for (const bad of ["tuần sau", "2026-02-30", undefined]) assert.deepEqual(parseTime(bad), { day: "", at: "" });
});

test("proxy: only whitelisted endpoints; key lookup", () => {
  assert.ok(isAllowed("POST", "leads"));
  for (const path of ["admin/feedback", "docs", "chat", "../admin/feedback"]) assert.ok(!isAllowed("GET", path));
  assert.equal(apiKey({ API_KEYS: "ui:abc, bob:def" }), "abc");
  assert.equal(apiKey({ API_KEYS: "bare" }), "bare");
  assert.equal(apiKey({ PRESALES_API_KEY: "own", API_KEYS: "ui:abc" }), "own");
  assert.equal(apiKey({}), "");
});
