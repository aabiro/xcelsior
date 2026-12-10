/**
 * The buttons at the foot of a billing form. They stay in view while the form
 * scrolls: the card form is an iframe, so a wheel over it scrolled nothing and
 * the buttons sat out of reach below the panel (owner, 2026-12-09).
 */
export function ModalFooter({ children }: { children: React.ReactNode }) {
  return (
    <div
      className="sticky -bottom-6 z-10 -mx-6 -mb-6 mt-5 flex gap-3 border-t border-[var(--edge)] bg-[var(--popover-solid)] px-6 py-4"
      data-testid="modal-footer"
    >
      {children}
    </div>
  );
}
