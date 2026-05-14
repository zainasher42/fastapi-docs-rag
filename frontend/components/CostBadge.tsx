"use client";

import type { CostInfo } from "@/lib/types";

type Props = { total: CostInfo };

export function CostBadge({ total }: Props) {
  if (total.usd === 0 && total.input_tokens === 0) return null;
  return (
    <div className="fixed bottom-3 right-3 bg-white border border-slate-200 rounded-full shadow-sm px-3 py-1.5 text-xs text-slate-600 flex items-center gap-2">
      <span className="w-1.5 h-1.5 rounded-full bg-accent" />
      <span>session: ${total.usd.toFixed(4)}</span>
      <span className="text-slate-300">·</span>
      <span>
        {total.input_tokens.toLocaleString()} in / {total.output_tokens.toLocaleString()} out
      </span>
    </div>
  );
}
