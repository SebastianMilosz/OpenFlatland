#include "energy_point.hpp"
#include "entity_shell.hpp"

#include <algorithm>

using namespace codeframe;

const sf::Color EnergyPoint::ACTIVE_COLOR  = sf::Color::Green;
const sf::Color EnergyPoint::DORMANT_COLOR = sf::Color(0, 80, 0);

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnergyPoint::EnergyPoint( const std::string& name, const codeframe::Point2D<int>& position ) :
    ConstElement( name ),
    Position   ( this, "Pos"        , Point2D<int>( position ), cPropertyInfo().Kind( KIND_2DPOINT ).Description("Position") ),
    Energy     ( this, "Energy"     , 0.0F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy") ),
    MaxEnergy  ( this, "MaxEnergy"  , 500.0F                  , cPropertyInfo().Kind( KIND_REAL    ).Description("MaxEnergy") ),
    GrowRate   ( this, "GrowRate"   , 0.5F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy added per step") ),
    Permanent  ( this, "Permanent"  , false                   , cPropertyInfo().Kind( KIND_LOGIC   ).Description("Rests and grows again after eaten, otherwise removed") ),
    RegrowDelay( this, "RegrowDelay", 600                     , cPropertyInfo().Kind( KIND_NUMBER  ).Description("Steps a permanent source rests after eaten") ),
    m_eaten( false ),
    m_dormantSteps( 0 ),
    m_foodFactor( 1.0F ),
    m_growFactor( 1.0F ),
    m_appliedPosition( position )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set(0, 0);
    shape->m_radius = SENSOR_RADIUS/sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type       = b2_staticBody;
    GetDescriptor().BodyDef.userData   = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.isSensor = true; // creatures pass through, vision rays still see it
    GetDescriptor().Color               = ACTIVE_COLOR;

    UpdateShape();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPoint::UpdateShape()
{
    const float maxEnergy = std::max((float)MaxEnergy, 1.0F);
    const float fill      = std::clamp((float)Energy / maxEnergy, 0.0F, 1.0F);
    const float radius    = MIN_RADIUS + (SENSOR_RADIUS - MIN_RADIUS) * fill;

    m_shape.setFillColor( (m_dormantSteps > 0) ? DORMANT_COLOR : ACTIVE_COLOR );
    m_shape.setRadius(radius);
    m_shape.setOrigin({radius, radius});
    m_shape.setPosition({(float)Position.GetConstValue().X(), (float)Position.GetConstValue().Y()});
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPoint::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    // Position from the property, so moving shows also while the simulation is paused
    sf::CircleShape shape = m_shape;
    shape.setPosition({(float)Position.GetConstValue().X(), (float)Position.GetConstValue().Y()});
    target.draw(shape, states);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EnergyPoint::ScentStrength() const
{
    if ((m_eaten == true) || (m_dormantSteps > 0))
    {
        return 0.0F;
    }

    return std::clamp(Energy.GetConstValue() / std::max(MaxEnergy.GetConstValue(), 1.0F), 0.0F, 1.0F);
}

/*****************************************************************************/
/**
  * @brief Gives all energy away, a permanent source starts resting
 **
******************************************************************************/
float EnergyPoint::TakeEnergy()
{
    const float energy = (float)Energy;

    Energy = 0.0F;

    if ((bool)Permanent == true)
    {
        m_dormantSteps = std::max((int)RegrowDelay, 1);
        SetColor(DORMANT_COLOR); // creatures see a resting source differently
    }
    else
    {
        m_eaten = true;
    }

    return energy;
}

/*****************************************************************************/
/**
  * @brief Follows position edits, grows, feeds the first touching creature
 **
******************************************************************************/
void EnergyPoint::synchronize( b2Body& body )
{
    const Point2D<int>& position = Position.GetConstValue();

    if ((position.X() != m_appliedPosition.X()) || (position.Y() != m_appliedPosition.Y()))
    {
        body.SetTransform( b2Vec2( (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                   (float)position.Y()/sDescriptor::PIXELS_IN_METER ), 0.0F );
        m_appliedPosition = position;
    }

    if (m_eaten == true)
    {
        return;
    }

    if (m_dormantSteps > 0)
    {
        if (--m_dormantSteps == 0)
        {
            SetColor(ACTIVE_COLOR);
        }
        UpdateShape();
        return;
    }

    Energy = std::min((float)Energy + (float)GrowRate * m_growFactor, (float)MaxEnergy);

    for (b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        PhysicsBody* otherBody = static_cast<PhysicsBody*>( edge->other->GetUserData() );
        EntityShell* shell     = dynamic_cast<EntityShell*>( otherBody );

        if ((EntityShell*)nullptr != shell)
        {
            shell->Energy().AddPlantFood( TakeEnergy() * m_foodFactor );
            break;
        }
    }

    UpdateShape();
}
