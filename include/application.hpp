#ifndef APPLICATION_HPP_INCLUDED
#define APPLICATION_HPP_INCLUDED

#include <serializable_object.hpp>

#include "world.hpp"
#include "entity_factory.hpp"
#include "const_elements_factory.hpp"
#include "energy_points_factory.hpp"
#include "environment_zones.hpp"
#include "environment_mechanisms.hpp"
#include "environment_flora.hpp"
#include "environment_fauna.hpp"
#include "simulation_probe.hpp"
#include "environment_editor.hpp"
#include "font_factory.hpp"
#include "gui_widgets_layer.hpp"
#include "entity.hpp"

class Application : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME("Application");
        CODEFRAME_META_BUILD_TYPE(codeframe::STATIC);

    public:
                 Application(std::string name, sf::RenderWindow& window);
        virtual ~Application() = default;

        void ProcesseEvents(const std::optional<sf::Event>& event);
        void ProcesseLogic();

    private:
            static constexpr float STEP_TIME = 1.0F / 60.0F;          // simulated time of one step, as the physics step
            inline static const sf::Time FRAME_STEP_BUDGET = sf::milliseconds(30); // GUI stays responsive at any speed
            static constexpr int   PARALLEL_FROM_SPEED = 4;            // 4x and faster, and Max, run creatures in parallel

            void ZoomViewAt(sf::Vector2i pixel, sf::RenderWindow& window, const float zoom);
            void SimulationStep();
            void ProcesseExport();
            void Shutdown();

            const float         m_zoomAmount;

            std::string         m_apiDir;
            std::string         m_cfgFilePath;
            std::string         m_perFilePath;
            std::string         m_logFilePath;
            std::string         m_guiFilePath;

            sf::RenderWindow&       m_Window;
            GUIWidgetsLayer         m_Widgets;
            World                   m_World;
            EntityFactory           m_EntityFactory;
            ConstElementsFactory    m_ConstElementsFactory;
            FontFactory             m_FontFactory;
            EnergyPointsFactory     m_EnergyPointsFactory; // last, configs load children by position
            EnvironmentZones        m_Zones;               // child of the world, after its existing children
            SimulationProbe         m_Probe;               // child of the world, debug records
            EnvironmentMechanisms   m_Mechanisms;          // child of the world, after the probe: gates, doors, boulders
            EnvironmentFlora        m_Flora;               // child of the world, after the mechanisms: plants and fruit
            EnvironmentFauna        m_Fauna;               // child of the world, after the flora: critters
            EnvironmentEditor       m_EnvironmentEditor;   // not a codeframe object, not stored
            const EntityShell*      m_editEntity = nullptr; // creature picked in edit mode, address only

            // Simulation speed
            sf::Clock               m_frameClock;
            float                   m_stepAccumulator = 0.0F;
            uint32_t                m_statSteps       = 0U;
            float                   m_statSeconds     = 0.0F;
            float                   m_lastStepsPerSecond = 0.0F;

            // Temporary
            int lineCreateState;
            sf::Vector2f startPoint;
            sf::Vector2f endPoint;
};

#endif // APPLICATION_HPP_INCLUDED
