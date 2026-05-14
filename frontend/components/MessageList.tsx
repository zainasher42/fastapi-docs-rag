"use client";

import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message } from "@/lib/types";
import { Citation } from "./Citation";

type Props = { messages: Message[] };

export function MessageList({ messages }: Props) {
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="max-w-3xl mx-auto px-4 py-16 text-center text-slate-500">
        <h1 className="text-2xl font-semibold text-slate-800 mb-2">
          Ask FastAPI Docs
        </h1>
        <p className="text-sm">
          Grounded answers from the official FastAPI documentation, with citations.
        </p>
        <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 gap-2 text-left text-sm">
          {[
            "What's the syntax for path parameters with type validation?",
            "How do I return a response model that excludes fields?",
            "Can I use BackgroundTasks with dependencies?",
            "Why would I use Annotated for dependencies?",
          ].map((q) => (
            <div
              key={q}
              className="border border-slate-200 rounded-lg px-3 py-2 text-slate-600"
            >
              {q}
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-3xl mx-auto px-4 py-6 space-y-6">
      {messages.map((m) => (
        <MessageBubble key={m.id} message={m} />
      ))}
      <div ref={endRef} />
    </div>
  );
}

function MessageBubble({ message }: { message: Message }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="bg-accent text-white rounded-2xl px-4 py-2 max-w-[85%] whitespace-pre-wrap">
          {message.text}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {message.phase === "retrieving" && (
        <PhaseIndicator label="Searching the docs…" />
      )}
      {message.phase === "generating" && message.text === "" && (
        <PhaseIndicator label="Generating answer…" />
      )}

      {message.text && (
        <div className="prose prose-slate max-w-none text-[15px] leading-7 text-slate-800">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.text}</ReactMarkdown>
        </div>
      )}

      {message.error && (
        <div className="border border-red-200 bg-red-50 text-red-700 rounded-lg px-3 py-2 text-sm">
          {message.error}
        </div>
      )}

      {message.citations && message.citations.length > 0 && (
        <div className="mt-2">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
            Sources
          </div>
          <div className="grid gap-2">
            {message.citations.map((c, i) => (
              <Citation key={c.chunk_id} index={i + 1} citation={c} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function PhaseIndicator({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-2 text-sm text-slate-500">
      <span className="inline-block w-2 h-2 rounded-full bg-accent animate-pulse" />
      {label}
    </div>
  );
}
