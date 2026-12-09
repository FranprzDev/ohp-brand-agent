import { defineSandbox } from "eve/sandbox";
import { HostSandbox } from "eve/sandbox/host";

export const environment = HostSandbox.environment();
export default defineSandbox(() => environment.open());
