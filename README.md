# Архитектура наземной инфраструктуры БпТС

Материалы курса РТУ МИРЭА: практические задания по взаимодействию беспилотных транспортных средств с наземной инфраструктурой.

## Практические работы

| № | Практика | Основные темы |
| --- | --- | --- |
| 01 | [Два робота в лабиринте](practices/01-maze-dispatcher/) | Диспетчеризация, MQTT, подтверждение команд, визуализация движения |
| 02 | [PointPillars на лидарных данных](practices/02-pointpillars/) | Запуск 3D-детектора на CPU, nuScenes-mini, precision и recall, Rerun |
| 03 | [Локализация NDT на карте Town01](practices/03-ndt-localization/) | PCD-карта, MCAP, начальная поза, параметры NDT, сравнение с Autoware |

## Как начать

```sh
git clone https://github.com/LIvanoff/autonomous-vehicle-ground-infrastructure.git
cd autonomous-vehicle-ground-infrastructure
```

Выберите практику в таблице выше, перейдите в её папку и следуйте её README. Например, для практики № 2: `cd practices/02-pointpillars`.

Каждая практика располагается в отдельной папке `practices/NN-topic/` со своим заданием, исходниками и зависимостями. Новые работы будут добавляться в этот репозиторий.
