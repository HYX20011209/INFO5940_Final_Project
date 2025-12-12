import "./globals.css";
import type { Metadata } from "next";
import "maplibre-gl/dist/maplibre-gl.css";

export const metadata: Metadata = {
  title: "Multi-Agent Task Planner",
  description: "Modern UI for the Multi-Agent Task Planner"
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="min-h-screen">{children}</div>
      </body>
    </html>
  );
}


