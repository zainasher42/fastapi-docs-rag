"use client";

import { useState, useRef, useEffect } from "react";

type Props = {
  onSubmit: (question: string) => void;
  disabled: boolean;
};

export function ChatInput({ onSubmit, disabled }: Props) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }, [value]);

  function submit() {
    const v = value.trim();
    if (!v || disabled) return;
    onSubmit(v);
    setValue("");
  }

  return (
    <div className="border-t border-slate-200 bg-white">
      <div className="max-w-3xl mx-auto px-4 py-4">
        <div className="flex items-end gap-2 rounded-xl border border-slate-300 focus-within:border-accent transition-colors px-3 py-2">
          <textarea
            ref={ref}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            rows={1}
            placeholder="Ask about FastAPI: routing, dependencies, Pydantic models, …"
            className="flex-1 resize-none bg-transparent outline-none text-[15px] leading-6 placeholder:text-slate-400"
            disabled={disabled}
          />
          <button
            onClick={submit}
            disabled={disabled || !value.trim()}
            className="rounded-lg bg-accent text-white text-sm font-medium px-3 py-1.5 hover:bg-accent-dark disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Send
          </button>
        </div>
        <div className="text-[11px] text-slate-400 mt-2 px-1">
          Press Enter to send, Shift+Enter for a new line.
        </div>
      </div>
    </div>
  );
}
