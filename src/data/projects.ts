export type ProjectStatus = "available" | "coming-soon";

export interface ProjectItem {
  readonly id: string;
  readonly slug: string;
  readonly category: string;
  readonly formatLabel: string;
  readonly title: string;
  readonly summary: string;
  readonly tags: readonly string[];
  readonly status: ProjectStatus;
  readonly statusLabel: string;
  readonly href?: string;
}

export const PROJECTS: readonly ProjectItem[] = [
  {
    id: "lenet-5",
    slug: "lenet-5",
    category: "Deep Learning · CNN",
    formatLabel: "Práctica interactiva",
    title: "Red Convolucional LeNet-5",
    summary:
      "Explora de forma interactiva cómo funciona la arquitectura propuesta por Yann LeCun (1998) mediante filtros convolucionales 5×5, submuestreo espacial y pesos compartidos para reconocer dígitos manuscritos (MNIST).",
    tags: ["CNN", "Conv2D", "MNIST", "Keras"],
    status: "coming-soon",
    statusLabel: "Próximamente · Práctica interactiva",
  },
];
