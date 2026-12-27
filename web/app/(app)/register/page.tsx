import { RegisterVoice } from "@/components/register-voice";
import { PageHeader } from "@/components/ui";

export const metadata = { title: "Register doctor voice" };

export default function RegisterPage() {
  return (
    <>
      <PageHeader title="Register doctor voice" />
      <RegisterVoice />
    </>
  );
}
