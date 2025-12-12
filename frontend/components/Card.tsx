import clsx from "clsx";

export function Card({
  children,
  className
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={clsx(
        "rounded-2xl border border-slate-800/80 bg-slate-900/60 shadow-soft backdrop-blur",
        className
      )}
    >
      {children}
    </div>
  );
}


