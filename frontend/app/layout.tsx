import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Ask FastAPI Docs",
  description: "RAG-grounded answers from the official FastAPI documentation.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-white text-slate-900 font-sans">
        {children}
      </body>
    </html>
  );
}
