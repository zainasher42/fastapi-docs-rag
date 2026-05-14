"use client";

import { useCallback, useRef, useState } from "react";
import { ChatInput } from "@/components/ChatInput";
import { MessageList } from "@/components/MessageList";
import { CostBadge } from "@/components/CostBadge";
import { streamQuery } from "@/lib/api";
import type { CostInfo, Message } from "@/lib/types";

export default function HomePage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [total, setTotal] = useState<CostInfo>({
    input_tokens: 0,
    output_tokens: 0,
    usd: 0,
  });
  const abortRef = useRef<AbortController | null>(null);

  const handleSubmit = useCallback(async (question: string) => {
    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: "user",
      text: question,
    };
    const assistantMsg: Message = {
      id: crypto.randomUUID(),
      role: "assistant",
      text: "",
      phase: "retrieving",
    };
    setMessages((m) => [...m, userMsg, assistantMsg]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      for await (const ev of streamQuery(question, controller.signal)) {
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id !== assistantMsg.id) return m;
            switch (ev.type) {
              case "status":
                return { ...m, phase: ev.phase };
              case "citations":
                return { ...m, citations: ev.citations };
              case "token":
                return { ...m, text: m.text + ev.text };
              case "cost":
                return { ...m, cost: ev.cost, phase: "done" };
              case "done":
                return { ...m, phase: "done" };
              case "error":
                return { ...m, error: ev.message, phase: "error" };
              default:
                return m;
            }
          })
        );

        if (ev.type === "cost") {
          setTotal((t) => ({
            input_tokens: t.input_tokens + ev.cost.input_tokens,
            output_tokens: t.output_tokens + ev.cost.output_tokens,
            usd: t.usd + ev.cost.usd,
          }));
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Unknown error";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsg.id ? { ...m, error: msg, phase: "error" } : m
        )
      );
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }, []);

  return (
    <main className="min-h-screen flex flex-col">
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-3xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-accent" />
            <span className="text-sm font-semibold text-slate-800">
              Ask FastAPI Docs
            </span>
          </div>
          <a
            href="https://fastapi.tiangolo.com"
            target="_blank"
            rel="noreferrer"
            className="text-xs text-slate-500 hover:text-accent"
          >
            fastapi.tiangolo.com →
          </a>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto">
        <MessageList messages={messages} />
      </div>

      <ChatInput onSubmit={handleSubmit} disabled={streaming} />
      <CostBadge total={total} />
    </main>
  );
}
