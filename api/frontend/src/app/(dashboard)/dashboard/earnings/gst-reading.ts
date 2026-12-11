export interface GstReading {
  determinable: boolean;
  totalRevenueCad: number | null;
  thresholdCad: number | null;
  mustRegister: boolean;
  message: string;
}

/** A failed revenue read is not zero and is not "registration not required". */
export function gstReading(value: {
  ok?: boolean;
  determinable?: boolean;
  total_revenue_cad?: number;
  threshold_cad?: number;
  must_register?: boolean;
  message?: string;
} | null | undefined): GstReading {
  const known = Boolean(
    value && value.ok !== false && value.determinable !== false && typeof value.total_revenue_cad === "number",
  );
  return {
    determinable: known,
    totalRevenueCad: known ? value!.total_revenue_cad! : null,
    thresholdCad: typeof value?.threshold_cad === "number" ? value.threshold_cad : null,
    mustRegister: known ? Boolean(value!.must_register) : false,
    message: typeof value?.message === "string" ? value.message : "",
  };
}
