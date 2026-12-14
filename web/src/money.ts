/** Indian digit grouping for a string of digits: 1500000 -> "15,00,000". */
function groupIndian(digits: string): string {
  if (digits.length <= 3) return digits;
  const lastThree = digits.slice(-3);
  let rest = digits.slice(0, -3);
  const parts: string[] = [];
  while (rest.length > 2) {
    parts.unshift(rest.slice(-2));
    rest = rest.slice(0, -2);
  }
  if (rest.length > 0) parts.unshift(rest);
  return [...parts, lastThree].join(",");
}

/**
 * Integer paise as "Rs 2,499" (".50" only when there are paise left over).
 * Money is always integer paise. Anything else (a fraction, NaN, a negative) gives null,
 * so the screen shows nothing instead of a wrong amount.
 */
export function formatRupees(paise: number): string | null {
  if (!Number.isSafeInteger(paise) || paise < 0) return null;
  const rupees = groupIndian(String(Math.floor(paise / 100)));
  const rest = paise % 100;
  return rest === 0 ? `Rs ${rupees}` : `Rs ${rupees}.${String(rest).padStart(2, "0")}`;
}
