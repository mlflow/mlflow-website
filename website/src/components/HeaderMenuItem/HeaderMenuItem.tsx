import Link from "@docusaurus/Link";
import { cn } from "../../utils";
import DownIcon from "@site/static/img/chevron-down-small.svg";
interface Props {
  href?: string;
  label: string;
  className?: string;
  onMouseEnter?: () => void;
  hasDropdown?: boolean;
  isActive?: boolean;
}

export const HeaderMenuItem = ({
  href,
  label,
  className,
  onMouseEnter,
  hasDropdown,
  isActive,
  ...props
}: Props) => {
  return (
    <Link
      href={href}
      className={cn(
        "flex items-center gap-2 py-2 text-white text-lg w-full md:w-auto cursor-pointer transition-colors duration-200 hover:!text-white/60",
        isActive && "shadow-[inset_0_-2px_0_0_white]",
        className,
      )}
      {...props}
    >
      {label}

      {hasDropdown && (
        <DownIcon
          className={cn(
            "w-6 h-6 transition-transform duration-300",
            isActive && "rotate-180",
          )}
        />
      )}
    </Link>
  );
};
