"use client";

import { useState } from "react";
import type { Citation as CitationType } from "@/lib/types";

type Props = {
  index: number;
  citation: CitationType;
};

export function Citation({ index, citation }: Props) {
  const [open, setOpen] = useState(false);
  const snippet = citation.content
    .replace(/^\[Source:[^\]]+\]\n?/, "")
    .replace(/^\[Section:[^\]]+\]\n?/, "")
    .trim()
    .slice(0, 280);

  return (
    <div className="border border-slate-200 rounded-lg overflow-hidden text-sm">
      <button
        onClick={() => setOpen(!open)}
        className="w-full text-left px-3 py-2 bg-slate-50 hover:bg-slate-100 transition-colors flex items-start gap-2"
      >
        <span className="inline-flex items-center justify-center min-w-6 h-6 rounded bg-accent-subtle text-accent-dark text-xs font-semibold">
          {index}
        </span>
        <div className="flex-1 min-w-0">
          <div className="font-medium text-slate-800 truncate">
            {citation.document_title}
          </div>
          <div className="text-xs text-slate-500 truncate">
            {citation.section_path || "(top level)"}
          </div>
        </div>
        <span className="text-slate-400 text-xs">{open ? "−" : "+"}</span>
      </button>
      {open && (
        <div className="px-3 py-3 text-slate-700 bg-white">
          <div className="text-xs text-slate-500 mb-2">
            score: {citation.score.toFixed(4)} ·{" "}
            <a
              href={citation.document_url}
              target="_blank"
              rel="noreferrer"
              className="text-accent hover:underline"
            >
              open on fastapi.tiangolo.com →
            </a>
          </div>
          <pre className="whitespace-pre-wrap text-[13px] leading-5 font-mono text-slate-700 max-h-72 overflow-y-auto">
            {snippet}
            {citation.content.length > snippet.length ? "…" : ""}
          </pre>
        </div>
      )}
    </div>
  );
}
