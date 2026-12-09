/**
 * Launching on a GPU picked on a profile. The profile page's own launch flow
 * (the pod section) listens for this event and calls `preventDefault()` when
 * it takes over; with no listener the renter lands in the launch dialog with
 * that GPU model chosen.
 */
import type { PodGpu } from "@/lib/profile-api";

export const PROFILE_LAUNCH_EVENT = "xcelsior:profile-launch";

/** `host_id` and `gpu_device_id` are what a launch pinned to that exact card sends. */
export interface ProfileLaunchDetail {
  host_id: string;
  gpu_device_id: string;
  model: string;
  handle: string;
}

export function launchHref(model: string): string {
  return `/dashboard/instances?launch=true&gpu=${encodeURIComponent(model)}`;
}

/** Ask the page to launch on `gpu`; returns the fallback path when nothing handled it. */
export function requestLaunch(gpu: PodGpu, handle: string): string | null {
  const detail: ProfileLaunchDetail = { host_id: gpu.host_id, gpu_device_id: gpu.gpu_device_id, model: gpu.model, handle };
  const handled = !window.dispatchEvent(new CustomEvent(PROFILE_LAUNCH_EVENT, { detail, cancelable: true }));
  return handled ? null : launchHref(gpu.model);
}
