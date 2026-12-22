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
      "Arquitectura pionera de Yann LeCun (1989–1998) que integró aprendizaje por gradientes de extremo a extremo y sentó el paradigma piramidal de las CNN modernas. Dibuja un dígito a mano alzada y explora sus 6 filtros, mapas de activación y predicciones reales en el navegador con TensorFlow.js.",
    tags: ["CNN", "MNIST", "Keras 3", "TensorFlow.js"],
    status: "available",
    statusLabel: "Explorar práctica interactiva",
    href: "/lenet-5/",
  },
];
