"use client";

import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { useAuth, type User } from "@/lib/auth";
import { getBillingCustomerId } from "@/lib/team-context";
import { recallPage, rememberPage } from "@/lib/page-memory";

type OwnerFields = Pick<User, "user_id" | "team_id" | "customer_id" | "billing_customer_id">;

/** Whose figures a page holds: the account, and the workspace (team, wallet) it acts in. */
export function memoryOwner(user: OwnerFields | null | undefined): string {
  if (!user?.user_id) return "";
  return [user.user_id, user.team_id ?? "", getBillingCustomerId(user)].join("|");
}

/**
 * `useState` that a dashboard page gets back when it is visited again in this
 * tab by the same account, so it paints what it last loaded at once while its
 * own fetch refreshes it. A first visit starts from `initial`.
 *
 * `key` names the value and is unique across pages ("overview.instances").
 * A value is remembered for the account that was signed in when it was set;
 * while signed out nothing is remembered or recalled.
 */
export function useRemembered<T>(key: string, initial: T): [T, Dispatch<SetStateAction<T>>] {
  const { user } = useAuth();
  const owner = memoryOwner(user);
  const ownerRef = useRef(owner);
  useEffect(() => {
    ownerRef.current = owner;
  }, [owner]);

  const [cell, setCell] = useState(() => {
    const held = recallPage<T>(owner, key);
    return { value: held ? held.value : initial, owner, set: false };
  });

  const set = useCallback<Dispatch<SetStateAction<T>>>((next) => {
    setCell((prev) => {
      const value = typeof next === "function" ? (next as (current: T) => T)(prev.value) : next;
      const nextOwner = ownerRef.current;
      if (prev.set && prev.owner === nextOwner && Object.is(prev.value, value)) return prev;
      return { value, owner: nextOwner, set: true };
    });
  }, []);

  useEffect(() => {
    if (cell.set) rememberPage(cell.owner, key, cell.value);
  }, [cell, key]);

  return [cell.value, set];
}
