/**
 * The HPC / Slurm console is one account's operator view.
 * The id is that account. Other admins, including the demo login, do not
 * see the sidebar tab or the page.
 */
export const HPC_CONSOLE_USER_ID = "user-20c2d5a87fe3";

export function canSeeHpcConsole(
  user: { user_id?: string | null } | null | undefined,
): boolean {
  return !!user?.user_id && user.user_id === HPC_CONSOLE_USER_ID;
}
