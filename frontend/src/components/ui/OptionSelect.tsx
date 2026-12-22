import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";

export interface OptionType<T = number> {
  label: string;
  value: T;
}

/** A menu of labelled values, styled as the rest of the app's inputs. */
export function OptionSelect<T>({
  options,
  value,
  onChange,
  placeholder,
  className,
  disabled = false,
  "aria-label": ariaLabel,
}: {
  options: OptionType<T>[];
  value: T | undefined;
  onChange: (value: T) => void;
  placeholder: string;
  className?: string;
  disabled?: boolean;
  "aria-label"?: string;
}) {
  return (
    <Combobox
      disabled={disabled}
      items={options}
      itemToStringValue={(item: OptionType<T>) => item.label}
      onValueChange={(e) => e && onChange(e.value)}
    >
      <ComboboxInput
        className={className}
        disabled={disabled}
        placeholder={placeholder}
        aria-label={ariaLabel}
        value={options.find((i) => i.value === value)?.label ?? ""}
      />
      <ComboboxContent>
        <ComboboxEmpty>No items found.</ComboboxEmpty>
        <ComboboxList>
          {(item: OptionType<T>) => (
            <ComboboxItem key={item.label} value={item}>
              {item.label}
            </ComboboxItem>
          )}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  );
}
