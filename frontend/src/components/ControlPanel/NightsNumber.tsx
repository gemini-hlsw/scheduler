import { Field } from "@/components/ui/field";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export function NightsNumber({
  vertical,
  nights,
  setNights,
}: {
  vertical?: boolean;
  nights: number;
  setNights: (nights: number) => void;
}) {
  return (
    <Field orientation={"horizontal"} className={cn(vertical ? "" : "w-fit")}>
      <Label
        className={cn("text-nowrap", vertical ? "w-36 shrink-0" : "w-fit")}
        htmlFor="nights"
      >
        Nights
      </Label>
      <Input
        className={cn(vertical ? "grow" : "w-20")}
        id="nights"
        onChange={(e) => setNights(parseFloat(e.target.value) || 0)}
        value={nights}
        type="number"
        step={1}
        aria-invalid={nights < 0 || nights > 183}
      />
    </Field>
  );
}
