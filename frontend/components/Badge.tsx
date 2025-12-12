import clsx from "clsx";

export function Badge({
  children,
  tone = "slate"
}: {
  children: React.ReactNode;
  tone?: "slate" | "blue" | "green" | "amber" | "red";
}) {
  const styles: Record<string, string> = {
    slate: "bg-slate-800/70 text-slate-200 ring-slate-700",
    blue: "bg-blue-500/15 text-blue-200 ring-blue-500/20",
    green: "bg-emerald-500/15 text-emerald-200 ring-emerald-500/20",
    amber: "bg-amber-500/15 text-amber-200 ring-amber-500/20",
    red: "bg-rose-500/15 text-rose-200 ring-rose-500/20"
  };
  return (
    <span
      className={clsx(
        "inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset",
        styles[tone]
      )}
    >
      {children}
    </span>
  );
}


